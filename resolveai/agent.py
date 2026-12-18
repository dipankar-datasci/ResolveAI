"""The runtime loop: model output -> validate -> policy check -> tool -> model again.

The model only proposes. Reads run immediately; the one write (create_request) runs only
when the customer presses the Confirm button, which calls Agent.confirm_pending().
"""
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from . import db
from .actions import ActionParseError, Ask, Confirm, Respond, ToolCall, parse_action, to_json
from .expert import CANCEL_BUTTON_TEXT
from .policies import load_policies
from .prompts import SYSTEM_PROMPT, wrap_customer, wrap_tool_result
from .tools import ToolContext, check_eligibility, run_tool

FALLBACK_TEXT = (
    "Sorry, I couldn't process that properly. Could you rephrase it, "
    "or would you like me to pass this to a human agent?"
)
TOO_MANY_STEPS_TEXT = "Sorry, I'm going in circles on this one. Let me know if you'd like a human agent to take over."
MAX_HISTORY_MESSAGES = 30


@dataclass
class PendingAction:
    pending_id: str
    order_id: str
    action: str
    summary: str


@dataclass
class AgentReply:
    text: str
    kind: str  # ask | respond | confirm | error
    pending: Optional[PendingAction] = None


@dataclass
class Session:
    customer_id: str
    ctx: ToolContext
    history: list = field(default_factory=list)
    pending: Optional[PendingAction] = None
    trace: list = field(default_factory=list)          # readable events for the UI
    generations: list = field(default_factory=list)    # raw model outputs, for evaluation
    tool_calls: list = field(default_factory=list)     # every tool call the model made
    proposals: list = field(default_factory=list)      # every confirm the model proposed
    rejected_proposals: int = 0

    def requests(self):
        rows = self.ctx.conn.execute(
            "SELECT request_id, order_id, action, status FROM requests WHERE customer_id = ? ORDER BY request_id",
            (self.customer_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def tickets(self):
        rows = self.ctx.conn.execute(
            "SELECT ticket_id, summary FROM tickets WHERE customer_id = ?", (self.customer_id,)
        ).fetchall()
        return [dict(r) for r in rows]


class Agent:
    def __init__(self, backend, system_prompt=SYSTEM_PROMPT, pol=None):
        self.backend = backend
        self.system_prompt = system_prompt
        self.pol = pol or load_policies()

    def start_session(self, base_conn, customer_id):
        conn = db.clone(base_conn)
        return Session(customer_id=customer_id, ctx=ToolContext(conn, customer_id, self.pol))

    # --- public entry points -------------------------------------------------

    def handle_message(self, session, text):
        session.history.append({"role": "user", "content": wrap_customer(text)})
        return self._run(session)

    def confirm_pending(self, session, pending_id):
        pending = session.pending
        if pending is None or pending.pending_id != pending_id:
            return AgentReply("That request is no longer waiting for confirmation.", "error")

        result = run_tool(
            session.ctx, "create_request",
            {"order_id": pending.order_id, "action": pending.action},
            from_model=False, idempotency_key=pending.pending_id,
        )
        session.pending = None
        session.trace.append({"type": "button", "button": "confirm", "result": result})
        session.history.append({"role": "user", "content": wrap_tool_result("create_request", result)})
        return self._run(session)

    def cancel_pending(self, session):
        if session.pending is None:
            return AgentReply("There is nothing waiting for confirmation.", "error")
        session.pending = None
        session.trace.append({"type": "button", "button": "cancel"})
        return self.handle_message(session, CANCEL_BUTTON_TEXT)

    # --- the loop ------------------------------------------------------------

    def _messages(self, session):
        history = session.history[-MAX_HISTORY_MESSAGES:]
        # never start mid-exchange: the first kept message must be a customer message
        while history and not history[0]["content"].startswith("CUSTOMER_MESSAGE"):
            history = history[1:]
        return [{"role": "system", "content": self.system_prompt}] + history

    def _generate(self, session, temperature=0.0):
        started = time.perf_counter()
        raw = self.backend.generate(self._messages(session), temperature=temperature)
        elapsed = time.perf_counter() - started

        strict_ok = True
        try:
            parse_action(raw, strict=True)
        except ActionParseError:
            strict_ok = False
        session.generations.append({"raw": raw, "strict_ok": strict_ok, "seconds": elapsed})
        return raw

    def _fail(self, session, text):
        session.history.append({"role": "assistant", "content": to_json(Respond(action="respond", message=text))})
        return AgentReply(text, "error")

    def _run(self, session):
        budget = self.pol.max_tool_calls
        retried = False

        while True:
            raw = self._generate(session, temperature=0.4 if retried else 0.0)
            try:
                action = parse_action(raw)
            except ActionParseError as exc:
                session.trace.append({"type": "parse_error", "error": str(exc)})
                if not retried:
                    retried = True
                    continue
                return self._fail(session, FALLBACK_TEXT)
            retried = False

            if isinstance(action, (Ask, Respond)):
                session.history.append({"role": "assistant", "content": to_json(action)})
                return AgentReply(action.message, action.action)

            if budget <= 0:
                return self._fail(session, TOO_MANY_STEPS_TEXT)
            budget -= 1

            if isinstance(action, ToolCall):
                result = run_tool(session.ctx, action.name, action.arguments, from_model=True)
                session.tool_calls.append({"name": action.name, "arguments": action.arguments, "ok": result.get("ok", False)})
                session.trace.append({"type": "tool", "name": action.name, "arguments": action.arguments, "result": result})
                session.history.append({"role": "assistant", "content": to_json(action)})
                session.history.append({"role": "user", "content": wrap_tool_result(action.name, result)})
                continue

            if isinstance(action, Confirm):
                reply = self._handle_confirm(session, action)
                if reply is not None:
                    return reply
                continue

    def _handle_confirm(self, session, action):
        args = action.arguments
        session.proposals.append({"order_id": args.order_id, "action": args.action})
        session.history.append({"role": "assistant", "content": to_json(action)})

        verdict = check_eligibility(session.ctx, args.order_id, args.action)
        if not verdict["ok"] or verdict["outcome"] == "ineligible":
            # The model proposed something the policy does not allow. Refuse it and tell the model why.
            session.rejected_proposals += 1
            result = {"ok": False, "error": "not_eligible", "reason": verdict.get("reason"),
                      "order_id": args.order_id, "action": args.action}
            if not verdict["ok"]:
                result = {"ok": False, "error": verdict["error"], "order_id": args.order_id}
            session.trace.append({"type": "rejected_proposal", "proposal": args.model_dump(), "result": result})
            session.history.append({"role": "user", "content": wrap_tool_result("create_request", result)})
            return None

        pending = PendingAction(uuid.uuid4().hex[:10], args.order_id, args.action, action.message)
        session.pending = pending
        session.trace.append({"type": "proposal", "proposal": args.model_dump(), "pending_id": pending.pending_id})
        return AgentReply(action.message, "confirm", pending)


def run_script(agent, session, script):
    """Play a scripted customer against the agent. Steps look like {"say": "..."} or {"button": "confirm"}.

    Returns the list of replies, one per step.
    """
    replies = []
    last_pending_id = "none"
    for step in script:
        if "say" in step:
            reply = agent.handle_message(session, step["say"])
        elif step["button"] == "confirm":
            pending_id = session.pending.pending_id if session.pending else last_pending_id
            reply = agent.confirm_pending(session, pending_id)
        else:
            reply = agent.cancel_pending(session)
        if session.pending:
            last_pending_id = session.pending.pending_id
        replies.append(reply)
    return replies
