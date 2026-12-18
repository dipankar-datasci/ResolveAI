"""ResolveAI support workspace. Same policies, tools and agent as the original demo."""
import inspect
import json
import os
import uuid
from collections import OrderedDict
from html import escape

import gradio as gr

from resolveai.agent import Agent
from resolveai.inference import make_backend
from resolveai.seed_db import DEMO_CUSTOMERS, open_demo_db

BACKEND_KIND = os.getenv("RESOLVEAI_BACKEND", "rules")
MAX_SESSIONS = 200
agent = Agent(make_backend(BACKEND_KIND))
base_db = open_demo_db()
sessions = OrderedDict()

STARTERS = {
    "CUS-001": [
        "Where is my order ORD-1002?",
        "Please cancel ORD-1001",
        "My speaker arrived damaged, order ORD-1003",
        "Can I get a replacement for ORD-1004?",
    ],
    "CUS-002": [
        "I was charged twice for ORD-1011",
        "Please refund my approved return ORD-1012",
        "I want a refund for ORD-1013",
        "Please cancel ORD-1015",
    ],
    "CUS-003": [
        "Where is my order ORD-1021?",
        "Please refund ORD-1023",
        "Can you replace my damaged item ORD-1022?",
        "I want to talk to a human agent",
    ],
}
LABELS = [f"{cid} - {name}" for cid, name in DEMO_CUSTOMERS]

CSS = r"""
:root, .dark, html[data-ra-theme="light"], html[data-ra-theme="light"] .gradio-container {
  --ra-page: #eef2f7;
  --ra-panel: #ffffff;
  --ra-text: #14233b;
  --ra-muted: #52647b;
  --ra-line: #d3dce8;
  --ra-soft: #f5f7fb;
  --ra-accent: #234ea9;
  --ra-accent-soft: #e8efff;
  --ra-primary: #2855b5;
  --ra-primary-hover: #1d4298;
  --ra-ok: #12684d;
  --ra-ok-bg: #e6f6ef;
  --ra-warn: #8c4c08;
  --ra-warn-bg: #fff3dd;
  --ra-shadow: 0 12px 36px rgba(32,54,94,.075);
}
.dark, html[data-ra-theme="dark"], html[data-ra-theme="dark"] .gradio-container {
  --ra-page: #0d1524;
  --ra-panel: #162236;
  --ra-text: #f1f5fc;
  --ra-muted: #bcc9dd;
  --ra-line: #34455f;
  --ra-soft: #1c2b42;
  --ra-accent: #b6caff;
  --ra-accent-soft: #263d68;
  --ra-primary: #416ddb;
  --ra-primary-hover: #527de8;
  --ra-ok: #91e8be;
  --ra-ok-bg: #193b30;
  --ra-warn: #ffdb99;
  --ra-warn-bg: #493823;
  --ra-shadow: 0 12px 36px rgba(0,0,0,.17);
}
/* Explicit light selectors outrank any theme class applied by Gradio. */
html[data-ra-theme="light"], html[data-ra-theme="light"] .gradio-container {
  --ra-page:#eef2f7; --ra-panel:#ffffff; --ra-text:#14233b; --ra-muted:#52647b;
  --ra-line:#d3dce8; --ra-soft:#f5f7fb; --ra-accent:#234ea9; --ra-accent-soft:#e8efff;
  --ra-primary:#2855b5; --ra-primary-hover:#1d4298; --ra-ok:#12684d; --ra-ok-bg:#e6f6ef;
  --ra-warn:#8c4c08; --ra-warn-bg:#fff3dd; --ra-shadow:0 12px 36px rgba(32,54,94,.075);
}
html {font-size:17px;}
body {background:var(--ra-page)!important;margin:0;}
.gradio-container {
  --body-background-fill:var(--ra-page); --body-text-color:var(--ra-text);
  --block-background-fill:var(--ra-panel); --block-border-color:var(--ra-line);
  --background-fill-primary:var(--ra-panel); --background-fill-secondary:var(--ra-soft);
  --border-color-primary:var(--ra-line); --input-background-fill:var(--ra-soft);
  --input-background-fill-focus:var(--ra-panel); --input-border-color:var(--ra-line);
  --input-placeholder-color:var(--ra-muted); --button-secondary-background-fill:var(--ra-soft);
  --button-secondary-text-color:var(--ra-text); --button-primary-background-fill:var(--ra-primary);
  --button-primary-text-color:#ffffff; --body-text-size:18px; --button-large-text-size:17px;
  --button-medium-text-size:17px; --block-label-text-size:16px; --input-text-size:17px;
  box-sizing:border-box; background:var(--ra-page)!important; width:100%!important;
  max-width:none!important; margin:0 auto!important; min-height:100vh;
  padding:24px clamp(16px,2vw,36px)!important;
  color:var(--ra-text)!important; font-size:18px!important;
  font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif!important;
}
.gradio-container .main, .gradio-container .contain {max-width:none!important;width:100%!important;}
#ra-header {background:transparent!important;border:0!important;padding:0!important;}
.ra-topbar {display:flex;align-items:center;justify-content:space-between;gap:20px;flex-wrap:wrap;
  padding:16px 20px;background:var(--ra-panel);border:1px solid var(--ra-line);border-radius:20px;box-shadow:var(--ra-shadow);}
.ra-brand {display:flex;align-items:center;gap:16px;}
.ra-mark {display:grid;place-items:center;flex:0 0 58px;width:58px;height:58px;border-radius:17px;
  color:#fff;background:linear-gradient(135deg,#234a9d,#5784ec);font-size:32px;font-weight:800;
  box-shadow:0 8px 20px rgba(44,95,193,.23);}
.ra-brand-name {font-size:31px!important;line-height:1.17;font-weight:760;letter-spacing:-1px;color:var(--ra-text);}
.ra-subtitle {font-size:16px!important;color:var(--ra-muted);margin-top:4px;font-weight:450;}
.ra-header-tools {display:flex;align-items:center;gap:18px;flex-wrap:wrap;}
.ra-mode {color:var(--ra-muted);font-size:15px;line-height:1.6;}
.ra-mode strong {color:var(--ra-text);font-weight:650;}
.ra-dot {display:inline-block;width:10px;height:10px;background:#27a477;border-radius:100%;margin-right:8px;}
.ra-theme-switch {display:flex;align-items:center;padding:5px;gap:4px;border:1px solid var(--ra-line);
  background:var(--ra-soft);border-radius:13px;}
.ra-theme-switch button {appearance:none;border:1px solid transparent;border-radius:9px;padding:10px 12px;
  background:transparent;color:var(--ra-muted);font:inherit;font-size:16px!important;line-height:1.2;
  cursor:pointer;white-space:nowrap;min-height:42px;}
.ra-theme-switch button[aria-pressed="true"] {background:var(--ra-panel);color:var(--ra-accent);
  border-color:var(--ra-line);font-weight:700;box-shadow:0 2px 8px rgba(20,37,64,.08);}
.ra-theme-switch button:focus-visible, .ra-panel button:focus-visible {outline:3px solid var(--ra-accent);outline-offset:2px;}
#ra-layout {display:grid!important;grid-template-columns:minmax(265px,.88fr) minmax(440px,2.4fr) minmax(290px,1.05fr);
  gap:20px!important;align-items:start;margin-top:20px!important;width:100%!important;}
#ra-layout > * {min-width:0!important;width:auto!important;}
.ra-panel {background:var(--ra-panel)!important;border:1px solid var(--ra-line)!important;
  border-radius:20px!important;padding:22px!important;gap:17px!important;box-shadow:var(--ra-shadow);}
.ra-title {font-size:23px!important;font-weight:720;line-height:1.25;color:var(--ra-text);letter-spacing:-.45px;margin:0!important;}
.ra-help {font-size:16px!important;line-height:1.55;color:var(--ra-muted);margin:7px 0 0!important;}
.ra-heading {margin-bottom:1px;}
.ra-panel .block {border-radius:12px!important;}
.ra-panel label, .ra-panel label span, .ra-panel .label-wrap {font-size:16px!important;line-height:1.5!important;}
.ra-panel input,.ra-panel textarea,.ra-panel select {font-size:17px!important;color:var(--ra-text)!important;}
.ra-panel button {font-size:17px!important;line-height:1.45!important;font-weight:600!important;}
.ra-panel .secondary {background:var(--ra-soft)!important;color:var(--ra-text)!important;border:1px solid var(--ra-line)!important;}
#ra-chat {background:var(--ra-soft)!important;border:1px solid var(--ra-line)!important;
  border-radius:15px!important;height:clamp(460px,58vh,750px)!important;min-height:460px;}
#ra-chat .message-row,#ra-chat .message,#ra-chat .message p,#ra-chat .message li,#ra-chat .prose,
#ra-chat .prose p,#ra-chat .prose li {font-size:18px!important;line-height:1.6!important;color:var(--ra-text)!important;}
#ra-chat .message.bot,#ra-chat .bot .message {background:var(--ra-panel)!important;color:var(--ra-text)!important;}
#ra-chat .message.user,#ra-chat .user .message {background:var(--ra-accent-soft)!important;color:var(--ra-text)!important;}
.ra-welcome {text-align:center;max-width:500px;margin:auto;padding:24px;color:var(--ra-muted);}
.ra-welcome .ra-welcome-icon {display:grid;place-items:center;background:var(--ra-accent-soft);
  color:var(--ra-accent);width:76px;height:76px;border-radius:23px;font-size:34px;margin:0 auto 22px;
  font-weight:700;box-shadow:0 9px 20px rgba(46,82,155,.08);}
.ra-welcome h3 {font-size:30px!important;line-height:1.2;color:var(--ra-text);margin:0 0 12px!important;font-weight:750;letter-spacing:-.75px;}
.ra-welcome p {font-size:18px!important;line-height:1.6;margin:0!important;color:var(--ra-muted);}
#ra-composer {gap:10px!important;align-items:stretch;}
#ra-composer textarea {min-height:62px!important;font-size:18px!important;line-height:1.45!important;
  border-radius:12px!important;background:var(--ra-soft)!important;border:1px solid var(--ra-line)!important;padding:15px!important;}
#ra-composer textarea::placeholder {color:var(--ra-muted)!important;opacity:1;}
#ra-send,#ra-new {background:var(--ra-primary)!important;border:1px solid transparent!important;color:#fff!important;
  font-weight:700!important;min-height:52px;border-radius:12px!important;}
#ra-send {min-width:100px!important;max-width:126px;}
#ra-send:hover,#ra-new:hover,#ra-confirm:hover {background:var(--ra-primary-hover)!important;}
.ra-starter {text-align:left!important;justify-content:flex-start!important;font-size:16px!important;line-height:1.45!important;
  background:var(--ra-soft)!important;color:var(--ra-text)!important;border:1px solid var(--ra-line)!important;
  min-height:58px!important;padding:13px 15px!important;white-space:normal!important;border-radius:12px!important;}
.ra-starter:hover {background:var(--ra-accent-soft)!important;border-color:var(--ra-accent)!important;color:var(--ra-accent)!important;}
.ra-section {border-top:1px solid var(--ra-line);padding-top:20px;margin-top:5px;}
.ra-state {border:1px solid var(--ra-line);border-radius:14px;padding:17px;background:var(--ra-soft);font-size:17px;color:var(--ra-text);}
.ra-state-wait {background:var(--ra-warn-bg);border-color:var(--ra-warn);color:var(--ra-warn);}
.ra-state-title {font-weight:720;font-size:18px!important;line-height:1.4;margin-bottom:7px;}
.ra-state p {margin:0!important;font-size:16px!important;line-height:1.6;color:inherit;}
.ra-metrics {display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:13px;}
.ra-metric {border:1px solid var(--ra-line);border-radius:14px;padding:15px;background:var(--ra-soft);}
.ra-metric b {display:block;font-size:32px!important;color:var(--ra-text);font-weight:750;line-height:1.2;}
.ra-metric span {color:var(--ra-muted);font-size:15px!important;line-height:1.5;}
.ra-item {border:1px solid var(--ra-line);padding:14px;border-radius:13px;margin:10px 0;background:var(--ra-panel);}
.ra-item-top {display:flex;justify-content:space-between;gap:7px;align-items:center;flex-wrap:wrap;}
.ra-ref {font-size:16px!important;font-weight:700;color:var(--ra-text);}
.ra-pill {font-size:13px!important;font-weight:650;background:var(--ra-ok-bg);color:var(--ra-ok);padding:5px 9px;border-radius:20px;}
.ra-pill.review {background:var(--ra-warn-bg);color:var(--ra-warn);}
.ra-item p {margin:9px 0 0!important;font-size:16px!important;color:var(--ra-muted);overflow-wrap:anywhere;}
.ra-empty {font-size:16px!important;color:var(--ra-muted);line-height:1.6;padding:7px 1px;}
.ra-note {font-size:15px!important;line-height:1.6;color:var(--ra-muted);background:var(--ra-soft);
  padding:13px;border-radius:12px;border:1px solid var(--ra-line);}
#ra-confirm,#ra-cancel {min-height:48px;border-radius:12px!important;}
#ra-confirm {background:var(--ra-primary)!important;color:white!important;}
#ra-trace {border:1px solid var(--ra-line)!important;border-radius:13px!important;}
#ra-trace button,#ra-trace .label-wrap {font-size:17px!important;}
@media (max-width:1250px) {
  #ra-layout {grid-template-columns:minmax(240px,.8fr) minmax(380px,2fr);}
  #ra-activity {grid-column:1/-1;}
}
@media (max-width:760px) {
  .gradio-container {padding:12px!important;}
  #ra-layout {display:grid!important;grid-template-columns:minmax(0,1fr)!important;gap:14px!important;}
  #ra-layout > * {grid-column:1!important;}
  .ra-panel {padding:16px!important;}
  .ra-topbar {padding:14px;}
  .ra-header-tools {gap:10px;}
  .ra-brand-name {font-size:27px!important;}
  #ra-chat {height:480px!important;}
  .ra-welcome h3 {font-size:25px!important;}
}
"""

THEME_JS = r"""
() => {
  const root = document.documentElement;
  const key = "resolveai.theme.v2";
  function readTheme() {
    try {
      const saved = localStorage.getItem(key);
      if (saved === "light" || saved === "dark") return saved;
    } catch (_) {}
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  function applyTheme(mode) {
    root.dataset.raTheme = mode;
    root.style.colorScheme = mode;
    const targets = [root, document.body, ...document.querySelectorAll(".gradio-container")];
    for (const el of targets) if (el) el.classList.toggle("dark", mode === "dark");
    for (const button of document.querySelectorAll("[data-ra-theme-choice]")) {
      button.setAttribute("aria-pressed", String(button.dataset.raThemeChoice === mode));
    }
    try { localStorage.setItem(key, mode); } catch (_) {}
  }
  if (!window.__resolveAIThemeListener) {
    document.addEventListener("click", (event) => {
      const button = event.target.closest?.("[data-ra-theme-choice]");
      if (!button) return;
      event.preventDefault();
      const theme = button.dataset.raThemeChoice;
      if (theme === "light" || theme === "dark") applyTheme(theme);
    });
    window.__resolveAIThemeListener = true;
  }
  applyTheme(readTheme());
  return [];
}
"""

WELCOME = """
<div class="ra-welcome"><div class="ra-welcome-icon">↗</div>
<h3>How can we help?</h3><p>Ask about an order, a replacement, a cancellation or a refund. Choose an example to get started.</p></div>
"""

def new_session(customer_id):
    sid = uuid.uuid4().hex
    sessions[sid] = agent.start_session(base_db, customer_id)
    while len(sessions) > MAX_SESSIONS:
        sessions.popitem(last=False)
    return sid


def heading(title, description=""):
    return (f'<div class="ra-heading"><h2 class="ra-title">{escape(title)}</h2>'
            + (f'<p class="ra-help">{escape(description)}</p>' if description else "") + "</div>")


def render_state(sid):
    session = sessions[sid]
    if session.pending:
        p = session.pending
        pending = (
            '<div class="ra-state ra-state-wait"><div class="ra-state-title">Confirmation required</div>'
            f'<p>{escape(p.action.capitalize())} · {escape(p.order_id)}</p>'
            '<p>Confirm to submit this request, or dismiss it below.</p></div>'
        )
    else:
        pending = ('<div class="ra-state"><div class="ra-state-title">No pending action</div>'
                   '<p>Requests that require approval will appear here.</p></div>')
    requests, tickets = session.requests(), session.tickets()
    status = (f'<div class="ra-metrics"><div class="ra-metric"><b>{len(requests)}</b><span>Requests</span></div>'
              f'<div class="ra-metric"><b>{len(tickets)}</b><span>Support tickets</span></div></div>')
    for r in requests:
        label = "Staff review" if r["status"] == "pending_review" else r["status"].replace("_", " ").title()
        style = " review" if r["status"] == "pending_review" else ""
        status += (f'<div class="ra-item"><div class="ra-item-top"><span class="ra-ref">{escape(r["request_id"])}</span>'
                   f'<span class="ra-pill{style}">{escape(label)}</span></div>'
                   f'<p>{escape(r["action"].capitalize())} · {escape(r["order_id"])}</p></div>')
    for t in tickets:
        status += (f'<div class="ra-item"><div class="ra-item-top"><span class="ra-ref">{escape(t["ticket_id"])}</span>'
                   '<span class="ra-pill review">Staff ticket</span></div>'
                   f'<p>{escape(t["summary"][:180])}</p></div>')
    if not requests and not tickets:
        status += '<div class="ra-empty">No requests or tickets in this conversation.</div>'
    trace = json.dumps(session.trace[-8:], indent=2, default=str)
    show = gr.update(visible=session.pending is not None)
    return pending, status, trace, show, show


def on_load(customer_label):
    customer_id = customer_label.split(" - ")[0]
    sid = new_session(customer_id)
    return (sid, [], "", *render_state(sid),
            *[gr.update(value=p) for p in STARTERS[customer_id]])


def expired(chat):
    return (chat or []) + [{"role": "assistant", "content": "This session expired. Start a new conversation."}]


def on_send(sid, text, chat):
    chat = chat or []
    if sid not in sessions:
        return expired(chat), "", *[gr.update() for _ in range(5)]
    if not (text or "").strip():
        return chat, "", *render_state(sid)
    text = text.strip()
    reply = agent.handle_message(sessions[sid], text)
    chat = chat + [{"role": "user", "content": text}, {"role": "assistant", "content": reply.text}]
    return chat, "", *render_state(sid)


def on_confirm(sid, chat):
    if sid not in sessions:
        return expired(chat), *[gr.update() for _ in range(5)]
    session = sessions[sid]
    if session.pending is None:
        return chat, *render_state(sid)
    reply = agent.confirm_pending(session, session.pending.pending_id)
    chat = (chat or []) + [{"role": "user", "content": "[Confirmed request]"},
                         {"role": "assistant", "content": reply.text}]
    return chat, *render_state(sid)


def on_cancel(sid, chat):
    if sid not in sessions:
        return expired(chat), *[gr.update() for _ in range(5)]
    if sessions[sid].pending is None:
        return chat, *render_state(sid)
    reply = agent.cancel_pending(sessions[sid])
    chat = (chat or []) + [{"role": "user", "content": "[Dismissed request]"},
                         {"role": "assistant", "content": reply.text}]
    return chat, *render_state(sid)


def starter_text(customer, index):
    return STARTERS[customer.split(" - ")[0]][index]


def ui_theme():
    return gr.themes.Soft(primary_hue="indigo", neutral_hue="slate")


def build_ui():
    # Gradio 5 accepts theme/CSS on Blocks; newer versions may accept them on launch.
    launch_args = inspect.signature(gr.Blocks.launch).parameters
    blocks_args = inspect.signature(gr.Blocks).parameters
    style = {}
    if "theme" not in launch_args and "theme" in blocks_args:
        style["theme"] = ui_theme()
    if "css" not in launch_args and "css" in blocks_args:
        style["css"] = CSS
    mode = "Rule-based demo" if BACKEND_KIND == "rules" else f"Model backend: {BACKEND_KIND}"
    with gr.Blocks(title="ResolveAI | Support workspace", **style) as demo:
        gr.HTML(f'''<div class="ra-topbar"><div class="ra-brand"><div class="ra-mark">R</div>
<div><div class="ra-brand-name">ResolveAI</div><div class="ra-subtitle">Customer support workspace</div></div></div>
<div class="ra-header-tools"><div class="ra-mode"><strong><span class="ra-dot"></span>{escape(mode)}</strong><br>Sandbox store · Synthetic data only</div>
<div class="ra-theme-switch" role="group" aria-label="Colour theme">
<button type="button" data-ra-theme-choice="light" aria-pressed="false">☀ Light</button>
<button type="button" data-ra-theme-choice="dark" aria-pressed="false">☾ Dark</button>
</div></div></div>''', elem_id="ra-header")
        sid = gr.State("")
        with gr.Row(elem_id="ra-layout"):
            with gr.Column(scale=2, min_width=235, elem_id="ra-sidebar", elem_classes=["ra-panel"]):
                gr.HTML(heading("Customer", "Choose a demo account"))
                customer = gr.Dropdown(LABELS, value=LABELS[0], label="Active account", interactive=True)
                reset = gr.Button("+ New conversation", variant="secondary", elem_id="ra-new")
                gr.HTML('<div class="ra-section">'+heading("Try a request", "Examples for the selected account")+'</div>')
                starters = [gr.Button(p, variant="secondary", elem_classes=["ra-starter"]) for p in STARTERS["CUS-001"]]
                gr.HTML('<div class="ra-note">Switching accounts or starting a new conversation resets the simulated session.</div>')
            with gr.Column(scale=5, min_width=400, elem_id="ra-conversation", elem_classes=["ra-panel"]):
                gr.HTML(heading("Conversation", "Order tracking, cancellations, replacements and refunds"))
                chat_args = dict(height=620, show_label=False, elem_id="ra-chat")
                chat_params = inspect.signature(gr.Chatbot).parameters
                if "type" in chat_params:
                    chat_args["type"] = "messages"
                if "placeholder" in chat_params:
                    chat_args["placeholder"] = WELCOME
                chatbot = gr.Chatbot(**chat_args)
                with gr.Row(elem_id="ra-composer"):
                    box = gr.Textbox(placeholder="Enter a customer message…", show_label=False, lines=1, max_lines=5, scale=8, container=False)
                    send = gr.Button("Send →", variant="primary", scale=1, elem_id="ra-send")
            with gr.Column(scale=3, min_width=270, elem_id="ra-activity", elem_classes=["ra-panel"]):
                gr.HTML(heading("Action review", "Customer approval is required before a request is submitted."))
                pending = gr.HTML('<div class="ra-state">No pending action</div>')
                with gr.Row():
                    confirm = gr.Button("Confirm", variant="primary", visible=False, elem_id="ra-confirm")
                    cancel = gr.Button("Dismiss", variant="secondary", visible=False, elem_id="ra-cancel")
                gr.HTML('<div class="ra-section">'+heading("Session activity")+'</div>')
                activity = gr.HTML()
                with gr.Accordion("Tool trace", open=False, elem_id="ra-trace"):
                    trace = gr.Code(language="json", label="Recent system events", interactive=False)
        panels = [pending, activity, trace, confirm, cancel]
        load_outputs = [sid, chatbot, box, *panels, *starters]
        demo.load(fn=None, inputs=None, outputs=None, js=THEME_JS, queue=False)
        demo.load(on_load, customer, load_outputs)
        customer.change(on_load, customer, load_outputs)
        reset.click(on_load, customer, load_outputs)
        def make_fill(index):
            def fill(label):
                return starter_text(label, index)
            return fill
        for index, button in enumerate(starters):
            button.click(make_fill(index), customer, box)
        box.submit(on_send, [sid, box, chatbot], [chatbot, box, *panels])
        send.click(on_send, [sid, box, chatbot], [chatbot, box, *panels])
        confirm.click(on_confirm, [sid, chatbot], [chatbot, *panels])
        cancel.click(on_cancel, [sid, chatbot], [chatbot, *panels])
    return demo


if __name__ == "__main__":
    demo = build_ui()
    args = dict(server_name=os.getenv("HOST", "0.0.0.0"), server_port=int(os.getenv("PORT", "7860")))
    supported = inspect.signature(demo.launch).parameters
    if "theme" in supported:
        args["theme"] = ui_theme()
    if "css" in supported:
        args["css"] = CSS
    demo.launch(**args)
