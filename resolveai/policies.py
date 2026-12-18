"""Business rules. Plain functions over plain dicts so they are easy to unit test."""
from dataclasses import dataclass
from datetime import date

from .config import policy_config
from .util import days_between, today_from_config


@dataclass(frozen=True)
class Policies:
    today: date
    statuses: tuple
    cancellable: tuple
    replacement_window_days: int
    refund_review_threshold_paise: int
    max_tool_calls: int


def load_policies():
    cfg = policy_config()
    return Policies(
        today=today_from_config(cfg),
        statuses=tuple(cfg["order_statuses"]),
        cancellable=tuple(cfg["cancellable_statuses"]),
        replacement_window_days=int(cfg["replacement_window_days"]),
        refund_review_threshold_paise=int(cfg["refund_review_threshold_paise"]),
        max_tool_calls=int(cfg["max_tool_calls_per_turn"]),
    )


def _result(outcome, reason, **extra):
    return {"outcome": outcome, "reason": reason, **extra}


def evaluate_cancel(order, pol):
    status = order["status"]
    if status in pol.cancellable:
        return _result("eligible", "not_shipped_yet", order_status=status)
    reasons = {"shipped": "already_shipped", "delivered": "already_delivered", "cancelled": "already_cancelled"}
    return _result("ineligible", reasons[status], order_status=status)


def evaluate_replace(order, items, pol):
    status = order["status"]
    if status != "delivered" or not order.get("delivery_date"):
        return _result("ineligible", "not_delivered", order_status=status)

    elapsed = days_between(pol.today, order["delivery_date"])
    if elapsed > pol.replacement_window_days:
        return _result("ineligible", "window_expired", order_status=status, days_since_delivery=elapsed,
                       delivery_date=order["delivery_date"])

    for item in items:
        if item["stock"] < item["quantity"]:
            return _result("ineligible", "out_of_stock", order_status=status, days_since_delivery=elapsed,
                           delivery_date=order["delivery_date"])

    return _result("eligible", "within_window", order_status=status, days_since_delivery=elapsed,
                   delivery_date=order["delivery_date"])


def evaluate_refund(order, payments, pol):
    captured = [p for p in payments if p["status"] == "captured"]
    duplicates = [p for p in captured if p["is_duplicate"]]

    target, reason = None, None
    if duplicates:
        target, reason = duplicates[0], "duplicate_charge"
    elif order["return_status"] == "approved" and captured:
        target, reason = captured[0], "approved_return"

    if target is None:
        if any(p["status"] == "refunded" for p in payments):
            return _result("ineligible", "already_refunded", order_status=order["status"])
        if not captured:
            return _result("ineligible", "payment_not_captured", order_status=order["status"])
        return _result("ineligible", "no_refund_basis", order_status=order["status"])

    amount = target["amount_paise"]
    if amount > pol.refund_review_threshold_paise:
        return _result("pending_review", "amount_above_auto_limit", amount_paise=amount, basis=reason)
    return _result("eligible", reason, amount_paise=amount, basis=reason)
