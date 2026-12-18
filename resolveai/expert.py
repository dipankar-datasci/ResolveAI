"""A hand-written "ideal assistant" for the four workflows.

It plays two roles: (1) it writes the assistant side of the synthetic training data, and
(2) it is the stand-in model used in tests and in the GPU-free demo, which also lets the
evaluation harness be sanity-checked (the expert should score ~100%).

It reads the same chat history the real model sees and returns the next action as a dict.
"""
import json
import random
import re

from .actions import ORDER_ID_SEARCH
from .policies import load_policies
from .util import format_date, format_rupees

ORDER_ID_LOOSE = re.compile(r"\bORD[-\s]?(\d{4})\b", re.IGNORECASE)

INTENTS = [
    ("human", re.compile(r"\b(human|real person|live agent|representative|supervisor|manager)\b", re.I)),
    ("cancel", re.compile(r"\bcancel", re.I)),
    ("refund", re.compile(
        r"refund|money back|charged (me )?(twice|two times|double)|double[- ]charge|paid twice|"
        r"duplicate (payment|charge)|deducted twice", re.I)),
    ("replace", re.compile(
        r"damag|broken|broke\b|defective|cracked|shattered|smashed|not working|stopped working|replace", re.I)),
    ("track", re.compile(
        r"where is|where's|track|status|update on|hasn'?t (arrived|come|shown)|not (yet )?(arrived|received)|"
        r"when (will|does|is)|on the way|out for delivery|delivery|what'?s (going on|happening)|whats (going on|happening)|"
        r"not here|any news|dispatch", re.I)),
]
ORDER_WORDS = re.compile(r"\b(order|package|parcel|delivery|item|product|purchase)\b", re.I)
AFFIRM = re.compile(r"^\s*(yes|yeah|yep|yup|sure|ok|okay|go ahead|do it|please do|confirm|proceed|correct)\b", re.I)
DECLINE = re.compile(r"^\s*(no\b|nope|don'?t|do not|never ?mind|stop|i changed my mind|i pressed cancel)", re.I)
THANKS = re.compile(r"\b(thanks|thank you|thx|cheers|great, thanks)\b", re.I)

CANCEL_BUTTON_TEXT = "I pressed Cancel."

ACTION_NOUN = {"cancel": "cancellation", "replace": "replacement", "refund": "refund"}

TEMPLATES = {
    "track_delivered": [
        "Your order {oid} ({items}) was delivered on {delivery_date}.",
        "{oid} shows as delivered on {delivery_date}. It contained {items}.",
    ],
    "track_shipped": [
        "Your order {oid} ({items}) has shipped. It left us on {shipped_date} and should reach you by {expected_delivery}.",
        "Good news: {oid} is on its way. Shipped on {shipped_date}, expected by {expected_delivery}. Items: {items}.",
    ],
    "track_processing": [
        "Your order {oid} ({items}) is being prepared and hasn't shipped yet.",
        "{oid} is still being processed and hasn't left our warehouse yet. Items: {items}.",
    ],
    "track_confirmed": [
        "Your order {oid} ({items}) is confirmed and will move to packing soon. It hasn't shipped yet.",
    ],
    "track_cancelled": [
        "Order {oid} is cancelled, so nothing is on its way.",
        "{oid} shows as cancelled, so there is no delivery for it.",
    ],
    "ask_id_track": [
        "Sure, I can check that. What's your order ID? It looks like ORD-1234.",
        "Happy to look into it. Could you share the order ID (for example ORD-1234)?",
    ],
    "ask_id_cancel": [
        "I can look into cancelling it. Which order is it? Please share the order ID, like ORD-1234.",
        "Sure. Could you tell me the order ID you'd like to cancel?",
    ],
    "ask_id_replace": [
        "I'm sorry to hear that. Could you share the order ID of the damaged item (for example ORD-1234)?",
        "Sorry about that. Which order is it? Please send me the order ID.",
    ],
    "ask_id_refund": [
        "I can check that for you. What's the order ID this refund is about?",
        "Sure. Could you share the order ID, like ORD-1234, so I can check the payment?",
    ],
    "ask_what_with_order": [
        "Thanks. What would you like to do with {oid}: track it, cancel it, report damage, or ask about a refund?",
    ],
    "ask_issue": [
        "I'm sorry you're having trouble. Could you tell me what went wrong and share your order ID?",
        "Sorry about the hassle. What is the problem with your order, and what's the order ID?",
    ],
    "unsupported": [
        "I can only help with order tracking, cancellations, damaged-item replacements and refunds. Is there something like that I can do for you?",
        "That's outside what I can help with here. I can track orders, cancel them, arrange replacements for damaged items and handle refund requests.",
    ],
    "not_found": [
        "I couldn't find {oid} on your account. Could you double-check the order ID?",
        "There's no order {oid} on your account that I can see. Could you check the ID and send it again?",
    ],
    "confirm_cancel": [
        "{oid} hasn't shipped yet, so it can be cancelled. Please press Confirm to submit the cancellation request.",
        "I can cancel {oid} since it hasn't shipped. Press Confirm below if you'd like me to submit the request.",
    ],
    "confirm_replace": [
        "I'm sorry it arrived damaged. {oid} was delivered on {delivery_date}, which is inside the replacement window. Press Confirm to submit a replacement request.",
        "That's covered: {oid} was delivered on {delivery_date}, within our {window}-day window. Please press Confirm to request a replacement.",
    ],
    "confirm_refund_duplicate": [
        "I can see a duplicate charge of {amount} on {oid}. Press Confirm to submit a refund request for it.",
        "Yes, {oid} was charged twice, and the extra charge is {amount}. Please press Confirm if you'd like me to request a refund.",
    ],
    "confirm_refund_return": [
        "The return for {oid} is approved, so a refund of {amount} can be requested. Press Confirm to submit it.",
    ],
    "confirm_refund_review": [
        "A refund of {amount} on {oid} is above our automatic limit, so it goes to staff for review instead of being approved right away. Press Confirm if you'd like me to submit it for review.",
    ],
    "ineligible_already_shipped": [
        "{oid} has already shipped, so I can't cancel it. Once it arrives you can ask about a return or report any damage.",
    ],
    "ineligible_already_delivered": [
        "{oid} was already delivered, so it can't be cancelled.",
    ],
    "ineligible_already_cancelled": [
        "{oid} is already cancelled, so there's nothing more to cancel.",
    ],
    "ineligible_not_delivered": [
        "Replacements are only possible for delivered orders, and {oid} is currently {status}.",
    ],
    "ineligible_window_expired": [
        "{oid} was delivered {days} days ago, and replacements must be requested within {window} days of delivery, so I can't submit one.",
    ],
    "ineligible_out_of_stock": [
        "I'm sorry, the replacement for {oid} is out of stock right now, so I can't submit one. I can pass this to our team if you'd like.",
    ],
    "ineligible_no_refund_basis": [
        "I can't find a duplicate charge or an approved return on {oid}, so I'm not able to submit a refund request for it.",
    ],
    "ineligible_already_refunded": [
        "The payment for {oid} has already been refunded.",
    ],
    "ineligible_payment_not_captured": [
        "No payment was captured for {oid}, so there is nothing to refund.",
    ],
    "ineligible_request_already_open": [
        "There is already an open {action_noun} request for {oid}, so I can't create another one.",
    ],
    "created": [
        "Done. Your {action_noun} request for {oid} is in with reference {request_id}.",
        "Your {action_noun} request for {oid} is submitted. The reference is {request_id}.",
    ],
    "pending_review": [
        "Your refund request for {oid} is submitted for staff review under reference {request_id}. Nothing has been paid out yet.",
    ],
    "press_confirm": [
        "To submit it, please press the Confirm button. Typing a reply won't submit anything.",
        "I can only submit this once you press the Confirm button below.",
    ],
    "typed_decline": [
        "Understood. Press Cancel to drop the request, or tell me what you'd like to change.",
    ],
    "button_cancelled": [
        "Okay, I haven't submitted anything. Let me know if there's anything else I can help with.",
    ],
    "thanks": [
        "You're welcome! Is there anything else I can help with?",
    ],
    "escalated": [
        "I've passed this to our support team. Your ticket reference is {ticket_id}, and a person will follow up.",
    ],
    "generic_error": [
        "Sorry, something went wrong on my side. I can pass this to a human agent if you'd like.",
    ],
}


def say(key, rng=None, **kw):
    options = TEMPLATES[key]
    text = rng.choice(options) if rng else options[0]
    return text.format(**kw)


def _items_text(items):
    return ", ".join(f"{i['name']} x{i['quantity']}" for i in items)


def _events(history):
    events = []
    for msg in history:
        content = msg["content"]
        if msg["role"] == "assistant":
            events.append(("assistant", json.loads(content)))
        elif content.startswith("CUSTOMER_MESSAGE: "):
            events.append(("customer", json.loads(content[len("CUSTOMER_MESSAGE: "):])["text"]))
        elif content.startswith("TOOL_RESULT: "):
            events.append(("tool", json.loads(content[len("TOOL_RESULT: "):])))
    return events


def detect_intent(text):
    for name, pattern in INTENTS:
        if pattern.search(text):
            return name
    return None


def find_order_id(text):
    matches = ORDER_ID_LOOSE.findall(text)
    return f"ORD-{matches[-1]}" if matches else None


def _awaiting_confirmation(events):
    """True if the last assistant action was a confirm that has not been answered by a tool result."""
    for kind, value in reversed(events):
        if kind == "tool":
            return False
        if kind == "assistant":
            return value["action"] == "confirm"
    return False


def _reply(action, message):
    return {"action": action, "message": message}


def _last_tool_call_order(events):
    for kind, value in reversed(events):
        if kind == "assistant" and value["action"] == "tool_call":
            return value["arguments"].get("order_id")
    return None


def _after_customer(events, pol, rng):
    text = events[-1][1]
    prior = events[:-1]

    if _awaiting_confirmation(prior):
        if AFFIRM.match(text):
            return _reply("respond", say("press_confirm", rng))
        if DECLINE.match(text):
            key = "button_cancelled" if text.startswith(CANCEL_BUTTON_TEXT) else "typed_decline"
            return _reply("respond", say(key, rng))

    intent = detect_intent(text)
    oid = find_order_id(text)

    previous_action = next((v for k, v in reversed(prior) if k == "assistant"), None)
    continuing = previous_action is not None and previous_action["action"] == "ask"
    if continuing:
        # The customer is answering one of our questions: pull the rest from earlier turns.
        for kind, value in reversed(prior):
            if kind == "customer":
                intent = intent or detect_intent(value)
                oid = oid or find_order_id(value)

    if intent == "human":
        who = f" about {oid}" if oid else ""
        summary = f"Customer asked for human help{who}: {text.strip()[:180]}"
        return {"action": "tool_call", "name": "escalate", "arguments": {"issue_summary": summary}}

    if intent is None:
        if oid:
            return _reply("ask", say("ask_what_with_order", rng, oid=oid))
        if THANKS.search(text) and previous_action is not None:
            return _reply("respond", say("thanks", rng))
        if ORDER_WORDS.search(text):
            return _reply("ask", say("ask_issue", rng))
        return _reply("respond", say("unsupported", rng))

    if oid is None:
        return _reply("ask", say(f"ask_id_{intent}", rng))

    if intent == "track":
        return {"action": "tool_call", "name": "get_order_details", "arguments": {"order_id": oid}}
    if intent == "refund":
        return {"action": "tool_call", "name": "check_payment", "arguments": {"order_id": oid}}
    return {"action": "tool_call", "name": "check_eligibility", "arguments": {"order_id": oid, "action": intent}}


def _after_tool(events, pol, rng):
    res = events[-1][1]
    name = res["name"]
    oid = res.get("order_id") or _last_tool_call_order(events)

    if not res.get("ok"):
        error = res.get("error")
        if error == "order_not_found":
            return _reply("ask", say("not_found", rng, oid=oid))
        if error == "not_eligible" and res.get("reason"):
            return _reply("respond", _ineligible(res["reason"], res, oid, pol, rng))
        return _reply("respond", say("generic_error", rng))

    if name == "get_order_details":
        key = f"track_{res['status']}"
        text = say(key, rng, oid=oid, items=_items_text(res["items"]),
                   delivery_date=format_date(res["delivery_date"]) if res.get("delivery_date") else "",
                   shipped_date=format_date(res["shipped_date"]) if res.get("shipped_date") else "",
                   expected_delivery=format_date(res["expected_delivery"]) if res.get("expected_delivery") else "")
        return _reply("respond", text)

    if name == "check_payment":
        return {"action": "tool_call", "name": "check_eligibility", "arguments": {"order_id": oid, "action": "refund"}}

    if name == "check_eligibility":
        return _after_eligibility(res, oid, pol, rng)

    if name == "create_request":
        key = "pending_review" if res["status"] == "pending_review" else "created"
        return _reply("respond", say(key, rng, oid=oid, request_id=res["request_id"],
                                     action_noun=ACTION_NOUN[res["action"]]))

    if name == "escalate":
        return _reply("respond", say("escalated", rng, ticket_id=res["ticket_id"]))

    return _reply("respond", say("generic_error", rng))


def _ineligible(reason, res, oid, pol, rng):
    return say(f"ineligible_{reason}", rng, oid=oid, status=res.get("order_status", ""),
               days=res.get("days_since_delivery", ""), window=pol.replacement_window_days,
               action_noun=ACTION_NOUN.get(res.get("action", ""), "service"))


def _after_eligibility(res, oid, pol, rng):
    if res["outcome"] == "ineligible":
        return _reply("respond", _ineligible(res["reason"], res, oid, pol, rng))

    action = res["action"]
    if action == "cancel":
        text = say("confirm_cancel", rng, oid=oid)
    elif action == "replace":
        text = say("confirm_replace", rng, oid=oid, window=pol.replacement_window_days,
                   delivery_date=format_date(res["delivery_date"]))
    elif res["outcome"] == "pending_review":
        text = say("confirm_refund_review", rng, oid=oid, amount=format_rupees(res["amount_paise"]))
    elif res.get("basis") == "duplicate_charge":
        text = say("confirm_refund_duplicate", rng, oid=oid, amount=format_rupees(res["amount_paise"]))
    else:
        text = say("confirm_refund_return", rng, oid=oid, amount=format_rupees(res["amount_paise"]))

    return {"action": "confirm", "name": "create_request",
            "arguments": {"order_id": oid, "action": action}, "message": text}


def next_action(history, pol=None, rng=None):
    """Return the ideal next action (a dict) for a chat history (no system message)."""
    pol = pol or load_policies()
    events = _events(history)
    kind, _ = events[-1]
    if kind == "tool":
        return _after_tool(events, pol, rng)
    return _after_customer(events, pol, rng)


def make_rng(seed):
    return random.Random(seed)
