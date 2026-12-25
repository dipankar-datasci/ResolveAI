"""ResolveAI support workspace with an account-scoped synthetic order dashboard."""
import inspect
import json
import os
import uuid
from collections import OrderedDict
from html import escape

import gradio as gr

from resolveai.agent import Agent
from resolveai.inference import make_backend
from resolveai.sandbox import open_sandbox_db, list_customers, list_customer_orders
from resolveai.sandbox_ui import order_dashboard, starter_messages, policy_reference

BACKEND_KIND = os.getenv("RESOLVEAI_BACKEND", "rules")
MAX_SESSIONS = 200
agent = Agent(make_backend(BACKEND_KIND))
base_db = open_sandbox_db()
sessions = OrderedDict()

ACCOUNTS = {row["customer_id"]: row["name"] for row in list_customers(base_db)}
LABELS = [f"{cid} - {name}" for cid, name in ACCOUNTS.items()]
LABEL_TO_ID = dict(zip(LABELS, ACCOUNTS))
# All session-mutating UI callbacks use one queue group in this small demo.
SESSION_QUEUE = dict(concurrency_id="resolveai_session", concurrency_limit=1)

CSS = r"""
:root, html[data-ra-theme="light"] {
  --ra-page:#f5f6f7; --ra-panel:#fff; --ra-text:#172527; --ra-muted:#586a6c;
  --ra-line:#dce3e2; --ra-soft:#f4f7f6; --ra-accent:#006b60; --ra-accent-soft:#e7f3ef;
  --ra-primary:#007b6d; --ra-primary-hover:#00645a; --ra-ok:#17664a; --ra-ok-bg:#e5f4eb;
  --ra-warn:#8a520b; --ra-warn-bg:#fff2dd; --ra-danger:#a03138; --ra-danger-bg:#fcecee;
  --ra-header:#142725; --ra-header-text:#edf5f2;
}
html[data-ra-theme="dark"], .dark {
  --ra-page:#101918; --ra-panel:#172322; --ra-text:#e5eeeb; --ra-muted:#9eb1ac;
  --ra-line:#32423f; --ra-soft:#1b2a28; --ra-accent:#83d9c5; --ra-accent-soft:#203e38;
  --ra-primary:#117c6e; --ra-primary-hover:#0d6e62; --ra-ok:#91e1b4; --ra-ok-bg:#234035;
  --ra-warn:#f3c581; --ra-warn-bg:#49391e; --ra-danger:#f1a4a8; --ra-danger-bg:#472b30;
  --ra-header:#0d1917; --ra-header-text:#edf5f2;
}
html,body,.gradio-container {background:var(--ra-page)!important;color:var(--ra-text)!important;font-family:Inter,ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif!important;}
.gradio-container {max-width:none!important;padding:0!important;font-size:14px!important;}
.gradio-container .main {padding:0!important;}
#ra-shell {max-width:1540px!important;margin:0 auto!important;padding:0 26px 24px!important;gap:0!important;}
#ra-header {padding:0!important;border:0!important;background:transparent!important;}
.ra-topbar {display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap;background:var(--ra-header);color:var(--ra-header-text);padding:13px 28px;min-height:58px;}
.ra-brand {display:flex;align-items:center;gap:10px;}
.ra-mark {width:34px;height:34px;display:grid;place-items:center;border:1px solid #59978b;background:#284740;color:#e0faef;border-radius:6px;font-size:20px;font-weight:750;letter-spacing:-1px;}
.ra-brand-name {color:#edf5f2!important;font-weight:720;font-size:19px!important;letter-spacing:-.65px;line-height:1.15;}
.ra-subtitle {color:#adc5be;font-size:11px!important;letter-spacing:.035em;}
.ra-header-tools {display:flex;align-items:center;gap:18px;flex-wrap:wrap;}
.ra-mode {font-size:12px;display:flex;align-items:center;gap:8px;color:#c9ded6;}
.ra-dot {display:inline-block;width:7px;height:7px;border-radius:50%;background:#7ad2ad;}
.ra-mode strong {font-weight:650;color:var(--ra-header-text);}
.ra-theme-switch {display:flex;gap:2px;border:1px solid #48625c;border-radius:5px;padding:2px;}
.ra-theme-switch button {padding:5px 8px;border:0;border-radius:3px;background:transparent;color:#c9ded6;font-size:12px;font-weight:500;cursor:pointer;}
.ra-theme-switch button[aria-pressed="true"] {background:#3a5750;color:#fff;}
#ra-account-bar {align-items:center!important;gap:12px!important;padding:10px 0 8px!important;}
#ra-account-intro {flex:2 1 340px!important;min-width:220px!important;border:0!important;background:transparent!important;padding:0!important;}
.ra-page-title {font-size:24px!important;font-weight:700;letter-spacing:-.8px;margin:0!important;color:var(--ra-text);}
.ra-account-note {font-size:12px!important;color:var(--ra-muted);line-height:1.45;margin-top:3px;}
#ra-account {max-width:360px!important;min-width:240px!important;background:var(--ra-panel)!important;border:1px solid var(--ra-line)!important;border-radius:6px!important;padding:7px 10px!important;box-shadow:none!important;}
#ra-account input {font-size:13px!important;color:var(--ra-text)!important;}
#ra-account label {font-size:11px!important;color:var(--ra-muted)!important;}
#ra-new {min-width:155px!important;max-width:200px!important;min-height:39px!important;align-self:center!important;}
#ra-nav {border:0!important;background:transparent!important;}
#ra-nav > .tab-nav {border:0!important;border-bottom:1px solid var(--ra-line)!important;gap:24px!important;padding:0!important;}
#ra-nav .tab-nav button {font-size:14px!important;font-weight:580!important;color:var(--ra-muted)!important;border:0!important;border-radius:0!important;background:transparent!important;padding:12px 2px!important;}
#ra-nav .tab-nav button.selected, #ra-nav .tab-nav button[aria-selected="true"] {color:var(--ra-accent)!important;border-bottom:2px solid var(--ra-accent)!important;}
#ra-nav .tabitem {border:0!important;background:transparent!important;padding:16px 0 0!important;}
#ra-layout {display:grid!important;grid-template-columns:minmax(0,1fr) minmax(280px,340px);align-items:start;gap:18px!important;}
#ra-layout > * {min-width:0!important;width:auto!important;}
.ra-panel {background:var(--ra-panel)!important;border:1px solid var(--ra-line)!important;border-radius:8px!important;padding:16px!important;gap:12px!important;box-shadow:none!important;}
.ra-heading {margin:0;}
.ra-title {font-size:17px!important;color:var(--ra-text);font-weight:660;line-height:1.3;margin:0!important;letter-spacing:-.25px;}
.ra-help {font-size:12px!important;line-height:1.45;margin:4px 0 0!important;color:var(--ra-muted);}
.ra-panel .block {box-shadow:none!important;border-radius:5px!important;}
.ra-panel button,#ra-new {font-size:13px!important;font-weight:560!important;box-shadow:none!important;border-radius:5px!important;}
.ra-panel button.secondary,#ra-new {background:var(--ra-panel)!important;color:var(--ra-text)!important;border:1px solid var(--ra-line)!important;}
.ra-panel button.primary {background:var(--ra-primary)!important;color:white!important;border:1px solid var(--ra-primary)!important;}
.ra-panel button.primary:hover {background:var(--ra-primary-hover)!important;}
#ra-chat {background:var(--ra-panel)!important;border:1px solid var(--ra-line)!important;border-radius:6px!important;height:clamp(280px,36vh,500px)!important;min-height:280px!important;box-shadow:none!important;}
#ra-chat .message-row,#ra-chat .message,#ra-chat .message p,#ra-chat .message li,#ra-chat .prose,#ra-chat .prose p {font-size:14px!important;line-height:1.55!important;color:var(--ra-text)!important;}
#ra-chat .message.bot,#ra-chat .bot .message {background:var(--ra-soft)!important;color:var(--ra-text)!important;border:1px solid var(--ra-line)!important;box-shadow:none!important;}
#ra-chat .message.user,#ra-chat .user .message {background:var(--ra-accent-soft)!important;color:var(--ra-text)!important;box-shadow:none!important;border:0!important;}
.ra-welcome {margin:auto;max-width:360px;padding:18px;color:var(--ra-muted);text-align:left;}
.ra-welcome h3 {font-size:19px!important;font-weight:650;color:var(--ra-text);margin:0 0 8px!important;}
.ra-welcome p {font-size:14px!important;line-height:1.6;margin:0!important;}
#ra-composer {align-items:stretch!important;gap:8px!important;}
#ra-composer textarea {font-size:14px!important;background:var(--ra-panel)!important;color:var(--ra-text)!important;border:1px solid var(--ra-line)!important;border-radius:6px!important;padding:12px!important;min-height:44px!important;box-shadow:none!important;}
#ra-composer textarea::placeholder {color:var(--ra-muted)!important;}
#ra-send {min-width:90px!important;max-width:110px!important;}
#ra-suggestions {gap:6px!important;display:grid!important;grid-template-columns:repeat(2,minmax(0,1fr));}
#ra-suggestions > * {min-width:0!important;width:auto!important;}
.ra-prompt-label {font-size:11px!important;font-weight:650;color:var(--ra-muted);letter-spacing:.025em;}
.ra-starter {justify-content:flex-start!important;text-align:left!important;background:var(--ra-soft)!important;border:1px solid var(--ra-line)!important;color:var(--ra-text)!important;min-height:35px!important;padding:6px 10px!important;white-space:normal!important;font-size:12px!important;font-weight:500!important;}
.ra-starter:hover {background:var(--ra-accent-soft)!important;border-color:var(--ra-accent)!important;}
.ra-section {border-top:1px solid var(--ra-line);padding-top:13px;margin-top:2px;}
.ra-state {border-left:3px solid var(--ra-line);background:var(--ra-soft);padding:12px;border-radius:3px;color:var(--ra-text);}
.ra-state-wait {border-color:var(--ra-warn);background:var(--ra-warn-bg);color:var(--ra-warn);}
.ra-state-title {font-size:13px!important;line-height:1.4;font-weight:670;margin-bottom:4px;}
.ra-state p {font-size:12px!important;line-height:1.5;margin:0!important;color:inherit;}
.ra-metrics {display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:11px;}
.ra-metric {border-bottom:1px solid var(--ra-line);padding:3px 0 10px;}
.ra-metric b {font-size:26px!important;font-weight:670;display:block;color:var(--ra-text);font-variant-numeric:tabular-nums;}
.ra-metric span {font-size:12px!important;color:var(--ra-muted);}
.ra-item {border:1px solid var(--ra-line);padding:10px;border-radius:5px;margin:8px 0;}
.ra-item-top {display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;}
.ra-ref {font-size:13px!important;font-weight:650;color:var(--ra-text);}
.ra-pill,.ra-order-status {display:inline-block;white-space:nowrap;padding:3px 7px;border-radius:4px;background:var(--ra-soft);color:var(--ra-text);font-size:11px!important;font-weight:600;}
.ra-pill {background:var(--ra-ok-bg);color:var(--ra-ok);}
.ra-pill.review {background:var(--ra-warn-bg);color:var(--ra-warn);}
.ra-item p {font-size:12px!important;color:var(--ra-muted);margin:6px 0 0!important;overflow-wrap:anywhere;}
.ra-empty {font-size:12px!important;line-height:1.5;color:var(--ra-muted);}
#ra-trace {border:1px solid var(--ra-line)!important;border-radius:5px!important;}
#ra-trace button {font-size:13px!important;}
.ra-records {display:flex;flex-direction:column;gap:20px;}
.ra-order-meta {font-size:12px;color:var(--ra-muted);margin:5px 0 9px;}
.ra-evidence-title {margin:0 0 8px!important;font-size:16px!important;letter-spacing:-.2px;color:var(--ra-text);font-weight:650;}
.ra-order-scroll {overflow:auto;border:1px solid var(--ra-line);border-radius:5px;max-height:420px;}
.ra-order-table {width:100%;border-collapse:collapse;text-align:left;font-size:13px;color:var(--ra-text);font-variant-numeric:tabular-nums;}
.ra-order-table th,.ra-order-table td {border-bottom:1px solid var(--ra-line)!important;border-left:0!important;border-right:0!important;padding:10px 12px!important;white-space:nowrap;font-size:13px!important;}
.ra-order-table thead th {position:sticky;top:0;background:var(--ra-soft);color:var(--ra-muted);font-weight:600;font-size:11px!important;}
.ra-order-table tbody th {font-weight:650;}
.ra-order-table tbody tr:last-child td,.ra-order-table tbody tr:last-child th {border-bottom:0!important;}
.ra-order-status.delivered,.ra-order-status.captured {background:var(--ra-ok-bg);color:var(--ra-ok);}
.ra-order-status.shipped {background:var(--ra-accent-soft);color:var(--ra-accent);}
.ra-order-status.processing,.ra-order-status.confirmed {background:var(--ra-warn-bg);color:var(--ra-warn);}
.ra-order-status.cancelled,.ra-order-status.failed {background:var(--ra-danger-bg);color:var(--ra-danger);}
.ra-note {font-size:12px!important;color:var(--ra-muted);line-height:1.5;}
.ra-policy-list {display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0 24px;}
.ra-policy {border-bottom:1px solid var(--ra-line);padding:14px 0;}
.ra-policy h3 {font-size:14px!important;font-weight:660;color:var(--ra-text);margin:0 0 4px!important;}
.ra-policy p {font-size:13px!important;line-height:1.55;color:var(--ra-muted);margin:0!important;}
button:focus-visible,.ra-order-scroll:focus-visible {outline:2px solid var(--ra-accent)!important;outline-offset:2px;}
@media(max-width:900px) {#ra-shell {padding:0 12px 18px!important;}#ra-layout {grid-template-columns:minmax(0,1fr);}#ra-account {max-width:none!important;}#ra-account-bar {flex-wrap:wrap!important;}.ra-topbar {padding:12px;}.ra-header-tools{gap:8px;}.ra-policy-list{grid-template-columns:1fr;}}
@media(max-width:540px){#ra-suggestions{grid-template-columns:1fr;}#ra-new{max-width:none!important;}#ra-account-bar{display:flex!important;flex-direction:column!important;align-items:stretch!important;}.ra-header-tools{width:100%;justify-content:space-between;}.ra-mode{font-size:11px;}}
"""

THEME_JS = r"""
() => {
  const root = document.documentElement;
  const key = "resolveai.theme.v3";
  function readTheme() {
    try {
      const saved = localStorage.getItem(key);
      if (saved === "light" || saved === "dark") return saved;
    } catch (_) {}
    return "light";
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
<div class="ra-welcome"><h3>Start a support conversation</h3><p>Ask a question in your own words. You can look up the selected customer’s order IDs in Order records.</p></div>
"""

def new_session(customer_id, old_sid=None):
    if customer_id not in ACCOUNTS:
        raise ValueError("Unknown demo customer")
    old = sessions.pop(old_sid, None)
    if old is not None:
        old.ctx.conn.close()
    sid = uuid.uuid4().hex
    sessions[sid] = agent.start_session(base_db, customer_id)
    while len(sessions) > MAX_SESSIONS:
        _, evicted = sessions.popitem(last=False)
        evicted.ctx.conn.close()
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
    orders = list_customer_orders(session.ctx.conn, session.ctx.customer_id)
    suggestions = starter_messages(session.ctx, orders)
    return (pending, status, trace, show, show, order_dashboard(session.ctx, orders),
            *[gr.update(value=p, interactive=True) for p in suggestions])


def on_load(customer_label, old_sid=None):
    customer_id = LABEL_TO_ID.get(customer_label)
    if customer_id is None:
        raise gr.Error("Select a valid demo account.")
    sid = new_session(customer_id, old_sid)
    return (sid, [], "", *render_state(sid))


def expired_panels():
    return ('<div class="ra-state">Session expired. Start a new conversation.</div>',
            '<div class="ra-empty">Session unavailable.</div>', '[]',
            gr.update(visible=False), gr.update(visible=False),
            '<div class="ra-empty">Select a demo account to see orders.</div>',
            *[gr.update(interactive=False) for _ in range(4)])


def expired(chat):
    return (chat or []) + [{"role": "assistant", "content": "This session expired. Start a new conversation."}]


def on_send(sid, text, chat):
    chat = chat or []
    if sid not in sessions:
        return expired(chat), "", *expired_panels()
    if not (text or "").strip():
        return chat, "", *render_state(sid)
    text = text.strip()
    reply = agent.handle_message(sessions[sid], text)
    chat = chat + [{"role": "user", "content": text}, {"role": "assistant", "content": reply.text}]
    return chat, "", *render_state(sid)


def on_confirm(sid, chat):
    if sid not in sessions:
        return expired(chat), *expired_panels()
    session = sessions[sid]
    if session.pending is None:
        return chat, *render_state(sid)
    reply = agent.confirm_pending(session, session.pending.pending_id)
    chat = (chat or []) + [{"role": "user", "content": "[Confirmed request]"},
                         {"role": "assistant", "content": reply.text}]
    return chat, *render_state(sid)


def on_cancel(sid, chat):
    if sid not in sessions:
        return expired(chat), *expired_panels()
    if sessions[sid].pending is None:
        return chat, *render_state(sid)
    reply = agent.cancel_pending(sessions[sid])
    chat = (chat or []) + [{"role": "user", "content": "[Dismissed request]"},
                         {"role": "assistant", "content": reply.text}]
    return chat, *render_state(sid)


def starter_text(sid, index):
    session = sessions.get(sid)
    if session is None:
        return ""
    return starter_messages(session.ctx)[index]


def ui_theme():
    return gr.themes.Base(primary_hue="teal", neutral_hue="slate")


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
    with gr.Blocks(title="ResolveAI | Support operations", **style) as demo:
        gr.HTML(f'''<div class="ra-topbar"><div class="ra-brand"><div class="ra-mark">R</div>
<div><div class="ra-brand-name">ResolveAI</div><div class="ra-subtitle">Support operations</div></div></div>
<div class="ra-header-tools"><div class="ra-mode"><span class="ra-dot"></span><strong>{escape(mode)}</strong> · Synthetic sandbox</div>
<div class="ra-theme-switch" role="group" aria-label="Colour theme">
<button type="button" data-ra-theme-choice="light" aria-pressed="false">Light</button>
<button type="button" data-ra-theme-choice="dark" aria-pressed="false">Dark</button>
</div></div></div>''', elem_id="ra-header")
        sid = gr.State("")
        with gr.Column(elem_id="ra-shell"):
            with gr.Row(elem_id="ra-account-bar"):
                gr.HTML(f'<div class="ra-page-title">Customer service</div><div class="ra-account-note">{len(ACCOUNTS)} demo accounts · Synthetic data only · Do not enter personal data</div>', elem_id="ra-account-intro")
                customer = gr.Dropdown(LABELS, value=LABELS[0], label="Active customer", interactive=True, elem_id="ra-account", scale=1)
                reset = gr.Button("+ New conversation", variant="secondary", elem_id="ra-new", scale=0)
            with gr.Tabs(elem_id="ra-nav"):
                with gr.Tab("Support desk"):
                    with gr.Row(elem_id="ra-layout"):
                        with gr.Column(elem_id="ra-conversation", elem_classes=["ra-panel"]):
                            gr.HTML(heading("Conversation", "Switching customer or starting a new conversation resets the simulated session."))
                            chat_args = dict(height=420, show_label=False, elem_id="ra-chat")
                            chat_params = inspect.signature(gr.Chatbot).parameters
                            if "type" in chat_params:
                                chat_args["type"] = "messages"
                            if "placeholder" in chat_params:
                                chat_args["placeholder"] = WELCOME
                            if "show_share_button" in chat_params:
                                chat_args["show_share_button"] = False
                            if "show_copy_button" in chat_params:
                                chat_args["show_copy_button"] = True
                            chatbot = gr.Chatbot(**chat_args)
                            with gr.Row(elem_id="ra-composer"):
                                box = gr.Textbox(placeholder="Type a customer message…", show_label=False, lines=1, max_lines=4, scale=8, container=False)
                                send = gr.Button("Send", variant="primary", scale=1, elem_id="ra-send")
                            gr.HTML('<div class="ra-prompt-label">Suggested requests</div>')
                            with gr.Row(elem_id="ra-suggestions"):
                                starters = [gr.Button(p, variant="secondary", interactive=False, elem_classes=["ra-starter"])
                                            for p in ("Track an order", "Cancel an order", "Replace a damaged item", "Request a refund")]
                        with gr.Column(elem_id="ra-activity", elem_classes=["ra-panel"]):
                            gr.HTML(heading("Action review", "Requests require explicit customer approval."))
                            pending = gr.HTML('<div class="ra-state">No pending action</div>')
                            with gr.Row():
                                confirm = gr.Button("Confirm", variant="primary", visible=False, elem_id="ra-confirm")
                                cancel = gr.Button("Dismiss", variant="secondary", visible=False, elem_id="ra-cancel")
                            gr.HTML('<div class="ra-section">'+heading("Session activity")+'</div>')
                            activity = gr.HTML()
                            with gr.Accordion("Tool activity", open=False, elem_id="ra-trace"):
                                trace = gr.Code(language="json", label="Recent tool events", interactive=False)
                with gr.Tab("Order records"):
                    with gr.Column(elem_classes=["ra-panel"]):
                        gr.HTML(heading("Customer records", "Read-only business records from the active session. Use these to verify assistant responses."))
                        dashboard = gr.HTML('<div class="ra-empty">Choose an account to view records.</div>')
                with gr.Tab("Policy reference"):
                    with gr.Column(elem_classes=["ra-panel"]):
                        gr.HTML(heading("Store policies", "The same policy settings used by ResolveAI's server-side checks."))
                        gr.HTML(policy_reference(agent.pol))
                        gr.HTML('<div class="ra-note">This is a simulated store, not a production account or payment system. See <a href="https://github.com/dipankar-datasci/ResolveAI" target="_blank" rel="noopener noreferrer">project documentation and model evaluation</a> for measured results and limitations.</div>')
        panels = [pending, activity, trace, confirm, cancel, dashboard, *starters]
        load_outputs = [sid, chatbot, box, *panels]
        demo.load(fn=None, inputs=None, outputs=None, js=THEME_JS, queue=False)
        demo.load(on_load, [customer, sid], load_outputs, **SESSION_QUEUE)
        customer.change(on_load, [customer, sid], load_outputs, **SESSION_QUEUE)
        reset.click(on_load, [customer, sid], load_outputs, **SESSION_QUEUE)
        def make_fill(index):
            def fill(session_id):
                return starter_text(session_id, index)
            return fill
        for index, button in enumerate(starters):
            button.click(make_fill(index), sid, box, **SESSION_QUEUE)
        box.submit(on_send, [sid, box, chatbot], [chatbot, box, *panels], **SESSION_QUEUE)
        send.click(on_send, [sid, box, chatbot], [chatbot, box, *panels], **SESSION_QUEUE)
        confirm.click(on_confirm, [sid, chatbot], [chatbot, *panels], **SESSION_QUEUE)
        cancel.click(on_cancel, [sid, chatbot], [chatbot, *panels], **SESSION_QUEUE)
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
