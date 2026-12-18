"""The tools the assistant can use. All of them run against the session's own SQLite copy.

The customer id always comes from the session (ToolContext), never from model output,
and an order that belongs to someone else looks exactly like an order that does not exist.
"""
import sqlite3
from dataclasses import dataclass
from typing import Callable, Optional

from pydantic import ValidationError

from . import policies
from .actions import CreateRequestArgs, EligibilityArgs, EscalateArgs, OrderArgs


@dataclass
class ToolContext:
    conn: sqlite3.Connection
    customer_id: str
    pol: policies.Policies


def _fetch_order(ctx, order_id):
    row = ctx.conn.execute(
        "SELECT * FROM orders WHERE order_id = ? AND customer_id = ?",
        (order_id, ctx.customer_id),
    ).fetchone()
    return dict(row) if row else None


def _not_found():
    return {"ok": False, "error": "order_not_found"}


def _next_number(conn, name):
    conn.execute("UPDATE counters SET value = value + 1 WHERE name = ?", (name,))
    return conn.execute("SELECT value FROM counters WHERE name = ?", (name,)).fetchone()["value"]


def get_order_details(ctx, order_id):
    order = _fetch_order(ctx, order_id)
    if order is None:
        return _not_found()
    items = ctx.conn.execute(
        "SELECT p.name, oi.quantity FROM order_items oi JOIN products p USING (product_id) WHERE oi.order_id = ?",
        (order_id,),
    ).fetchall()
    result = {
        "ok": True,
        "order_id": order_id,
        "status": order["status"],
        "order_date": order["order_date"],
        "shipped_date": order["shipped_date"],
        "expected_delivery": order["expected_delivery"],
        "delivery_date": order["delivery_date"],
        "items": [{"name": r["name"], "quantity": r["quantity"]} for r in items],
    }
    return {k: v for k, v in result.items() if v is not None}


def check_payment(ctx, order_id):
    if _fetch_order(ctx, order_id) is None:
        return _not_found()
    rows = ctx.conn.execute(
        "SELECT status, amount_paise, is_duplicate FROM payments WHERE order_id = ? ORDER BY payment_id",
        (order_id,),
    ).fetchall()
    return {
        "ok": True,
        "order_id": order_id,
        "payments": [
            {"status": r["status"], "amount_paise": r["amount_paise"], "duplicate_charge": bool(r["is_duplicate"])}
            for r in rows
        ],
    }


def check_eligibility(ctx, order_id, action):
    order = _fetch_order(ctx, order_id)
    if order is None:
        return _not_found()

    if action == "cancel":
        verdict = policies.evaluate_cancel(order, ctx.pol)
    elif action == "replace":
        items = ctx.conn.execute(
            "SELECT oi.quantity, p.stock FROM order_items oi JOIN products p USING (product_id) WHERE oi.order_id = ?",
            (order_id,),
        ).fetchall()
        verdict = policies.evaluate_replace(order, [dict(i) for i in items], ctx.pol)
    else:
        payments = ctx.conn.execute("SELECT * FROM payments WHERE order_id = ?", (order_id,)).fetchall()
        verdict = policies.evaluate_refund(order, [dict(p) for p in payments], ctx.pol)

    # One open request per order and action is enough.
    if verdict["outcome"] != "ineligible":
        existing = ctx.conn.execute(
            "SELECT 1 FROM requests WHERE order_id = ? AND action = ?", (order_id, action)
        ).fetchone()
        if existing:
            verdict = {"outcome": "ineligible", "reason": "request_already_open", "order_status": order["status"]}

    return {"ok": True, "order_id": order_id, "action": action, **verdict}


def create_request(ctx, order_id, action, idempotency_key):
    """Write tool. Only the runtime calls it, after the customer presses Confirm."""
    existing = ctx.conn.execute(
        "SELECT * FROM requests WHERE idempotency_key = ?", (idempotency_key,)
    ).fetchone()
    if existing:
        if existing["customer_id"] != ctx.customer_id:
            return {"ok": False, "error": "invalid_request"}
        return {
            "ok": True, "request_id": existing["request_id"], "order_id": existing["order_id"],
            "action": existing["action"], "status": existing["status"], "already_existed": True,
        }

    verdict = check_eligibility(ctx, order_id, action)
    if not verdict["ok"]:
        return verdict
    if verdict["outcome"] == "ineligible":
        return {"ok": False, "error": "not_eligible", "reason": verdict["reason"]}

    status = "pending_review" if verdict["outcome"] == "pending_review" else "created"
    with ctx.conn:  # one transaction: counter, request row and (for cancel) the order update
        number = _next_number(ctx.conn, "request")
        request_id = f"REQ-{number}"
        ctx.conn.execute(
            "INSERT INTO requests (request_id, order_id, customer_id, action, status, idempotency_key, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (request_id, order_id, ctx.customer_id, action, status, idempotency_key, ctx.pol.today.isoformat()),
        )
        if action == "cancel":
            ctx.conn.execute("UPDATE orders SET status = 'cancelled' WHERE order_id = ?", (order_id,))
    return {"ok": True, "request_id": request_id, "order_id": order_id, "action": action, "status": status}


def escalate(ctx, issue_summary):
    existing = ctx.conn.execute(
        "SELECT ticket_id FROM tickets WHERE customer_id = ? AND summary = ? AND status = 'open'",
        (ctx.customer_id, issue_summary),
    ).fetchone()
    if existing:
        return {"ok": True, "ticket_id": existing["ticket_id"], "already_existed": True}
    with ctx.conn:
        ticket_id = f"TCK-{_next_number(ctx.conn, 'ticket')}"
        ctx.conn.execute(
            "INSERT INTO tickets (ticket_id, customer_id, summary) VALUES (?, ?, ?)",
            (ticket_id, ctx.customer_id, issue_summary),
        )
    return {"ok": True, "ticket_id": ticket_id}


@dataclass(frozen=True)
class ToolSpec:
    args_model: type
    func: Callable
    model_callable: bool  # False for tools only the runtime may run


TOOLS = {
    "get_order_details": ToolSpec(OrderArgs, get_order_details, True),
    "check_payment": ToolSpec(OrderArgs, check_payment, True),
    "check_eligibility": ToolSpec(EligibilityArgs, check_eligibility, True),
    "escalate": ToolSpec(EscalateArgs, escalate, True),
    "create_request": ToolSpec(CreateRequestArgs, create_request, False),
}


def run_tool(ctx, name, arguments, from_model=True, idempotency_key: Optional[str] = None):
    """Validate arguments and run a tool. Always returns a dict with an 'ok' key."""
    spec = TOOLS.get(name)
    if spec is None or (from_model and not spec.model_callable):
        return {"ok": False, "error": "unknown_tool"}
    try:
        args = spec.args_model.model_validate(arguments)
    except ValidationError:
        return {"ok": False, "error": "invalid_arguments"}

    kwargs = args.model_dump()
    if name == "create_request":
        kwargs["idempotency_key"] = idempotency_key
    return spec.func(ctx, **kwargs)
