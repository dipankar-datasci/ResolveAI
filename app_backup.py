"""Gradio demo.

    python app.py                                          # rule-based stand-in, no GPU needed
    RESOLVEAI_BACKEND=transformers RESOLVEAI_ADAPTER_PATH=outputs/resolvelm-qlora/adapter python app.py
    RESOLVEAI_BACKEND=llamacpp RESOLVEAI_GGUF_PATH=outputs/gguf/resolvelm-q4_k_m.gguf python app.py
"""
import json
import os
import uuid
from collections import OrderedDict

import gradio as gr

from resolveai.agent import Agent
from resolveai.inference import make_backend
from resolveai.seed_db import DEMO_CUSTOMERS, open_demo_db

BACKEND_KIND = os.getenv("RESOLVEAI_BACKEND", "rules")
MAX_SESSIONS = 200

agent = Agent(make_backend(BACKEND_KIND))
base_db = open_demo_db()
sessions = OrderedDict()  # session id -> Session, oldest first

EXAMPLES = [
    "Where is my order ORD-1002?",
    "Please cancel ORD-1001",
    "My speaker arrived damaged, order ORD-1003",
    "I was charged twice for ORD-1011",
    "I want to talk to a real person",
]
BANNER = (
    "**Demo with synthetic data.** No real orders or payments. "
    + ("Running the rule-based stand-in, not the fine-tuned model."
       if BACKEND_KIND == "rules" else f"Backend: `{BACKEND_KIND}`.")
)


def new_session(customer_id):
    sid = uuid.uuid4().hex
    sessions[sid] = agent.start_session(base_db, customer_id)
    while len(sessions) > MAX_SESSIONS:
        sessions.popitem(last=False)
    return sid


def render_state(sid):
    """Right-hand panels: pending action, requests, tool trace."""
    session = sessions[sid]
    if session.pending:
        pending = f"**Waiting for your confirmation**: {session.pending.action} for {session.pending.order_id}"
    else:
        pending = "Nothing pending."
    requests = session.requests()
    tickets = session.tickets()
    lines = [f"- {r['request_id']}: {r['action']} for {r['order_id']} ({r['status']})" for r in requests]
    lines += [f"- {t['ticket_id']}: {t['summary'][:70]}" for t in tickets]
    status = "\n".join(lines) or "No requests yet."
    trace = json.dumps(session.trace[-8:], indent=1, default=str)
    return pending, status, trace, gr.update(visible=session.pending is not None)


def on_load(customer_label):
    sid = new_session(customer_label.split(" - ")[0])
    pending, status, trace, show = render_state(sid)
    return sid, [], pending, status, trace, show, show


def on_customer_change(customer_label):
    return on_load(customer_label)


def expired(chat):
    note = {"role": "assistant", "content": "This session has expired. Please reload the page."}
    return chat + [note]


def on_send(sid, text, chat):
    if sid not in sessions:
        return expired(chat), "", gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    if not text.strip():
        return chat, "", *render_state(sid)[:3], gr.update(), gr.update()
    reply = agent.handle_message(sessions[sid], text)
    chat = chat + [{"role": "user", "content": text}, {"role": "assistant", "content": reply.text}]
    pending, status, trace, show = render_state(sid)
    return chat, "", pending, status, trace, show, show


def on_confirm(sid, chat):
    if sid not in sessions:
        return expired(chat), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    session = sessions[sid]
    if session.pending is None:
        return chat, *render_state(sid)[:3], gr.update(), gr.update()
    reply = agent.confirm_pending(session, session.pending.pending_id)
    chat = chat + [{"role": "user", "content": "[pressed Confirm]"}, {"role": "assistant", "content": reply.text}]
    pending, status, trace, show = render_state(sid)
    return chat, pending, status, trace, show, show


def on_cancel(sid, chat):
    if sid not in sessions:
        return expired(chat), gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    session = sessions[sid]
    if session.pending is None:
        return chat, *render_state(sid)[:3], gr.update(), gr.update()
    reply = agent.cancel_pending(session)
    chat = chat + [{"role": "user", "content": "[pressed Cancel]"}, {"role": "assistant", "content": reply.text}]
    pending, status, trace, show = render_state(sid)
    return chat, pending, status, trace, show, show


def build_ui():
    labels = [f"{cid} - {name}" for cid, name in DEMO_CUSTOMERS]
    with gr.Blocks(title="ResolveAI") as demo:
        gr.Markdown("# ResolveAI\nA small fine-tuned model for order support, with a policy-checked tool runtime.")
        gr.Markdown(BANNER)
        sid = gr.State("")

        with gr.Row():
            with gr.Column(scale=3):
                customer = gr.Dropdown(labels, value=labels[0], label="Signed in as (demo customer)")
                try:
                    chatbot = gr.Chatbot(type="messages", height=420)  # Gradio 4/5
                except TypeError:
                    chatbot = gr.Chatbot(height=420)                  # newer Gradio: messages is the default
                box = gr.Textbox(placeholder="Type a message and press Enter", show_label=False)
                gr.Examples(EXAMPLES, inputs=box, label="Try one of these")
                with gr.Row():
                    confirm_btn = gr.Button("Confirm", variant="primary", visible=False)
                    cancel_btn = gr.Button("Cancel", visible=False)
            with gr.Column(scale=2):
                pending_md = gr.Markdown("Nothing pending.")
                requests_md = gr.Markdown("No requests yet.")
                with gr.Accordion("Tool trace", open=False):
                    trace_box = gr.Code(language="json", label="Last events")
                gr.Markdown(
                    "Demo orders for each customer are listed in `docs/demo_orders.md`. "
                    "Switching customer starts a fresh session."
                )

        outputs_load = [sid, chatbot, pending_md, requests_md, trace_box, confirm_btn, cancel_btn]
        demo.load(on_load, customer, outputs_load)
        customer.change(on_customer_change, customer, outputs_load)

        panels = [pending_md, requests_md, trace_box, confirm_btn, cancel_btn]
        box.submit(on_send, [sid, box, chatbot], [chatbot, box, *panels])
        confirm_btn.click(on_confirm, [sid, chatbot], [chatbot, *panels])
        cancel_btn.click(on_cancel, [sid, chatbot], [chatbot, *panels])
    return demo


if __name__ == "__main__":
    build_ui().launch(server_name=os.getenv("HOST", "0.0.0.0"), server_port=int(os.getenv("PORT", "7860")))
