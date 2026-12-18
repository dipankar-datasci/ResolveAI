import re

import pytest

from resolveai import policies
from resolveai.db import SCHEMA_PATH
from resolveai.tools import check_eligibility
from resolveai.seed_db import add_order, build_fixture_db


def order(**kw):
    base = {"status": "delivered", "delivery_date": None, "return_status": "none"}
    return {**base, **kw}


def test_yaml_statuses_match_sql_constraint(pol):
    sql = SCHEMA_PATH.read_text()
    listed = re.search(r"status IN \('confirmed'[^)]*\)", sql).group(0)
    in_sql = set(re.findall(r"'(\w+)'", listed))
    assert in_sql == set(pol.statuses)


@pytest.mark.parametrize("status,outcome,reason", [
    ("confirmed", "eligible", "not_shipped_yet"),
    ("processing", "eligible", "not_shipped_yet"),
    ("shipped", "ineligible", "already_shipped"),
    ("delivered", "ineligible", "already_delivered"),
    ("cancelled", "ineligible", "already_cancelled"),
])
def test_cancel_by_status(pol, status, outcome, reason):
    verdict = policies.evaluate_cancel({"status": status}, pol)
    assert (verdict["outcome"], verdict["reason"]) == (outcome, reason)


@pytest.mark.parametrize("days_ago,expected", [(0, "eligible"), (7, "eligible"), (8, "ineligible")])
def test_replacement_window_boundary(pol, days_ago, expected):
    from datetime import timedelta
    delivered = (pol.today - timedelta(days=days_ago)).isoformat()
    verdict = policies.evaluate_replace(order(delivery_date=delivered), [{"quantity": 1, "stock": 3}], pol)
    assert verdict["outcome"] == expected
    if expected == "ineligible":
        assert verdict["reason"] == "window_expired"


def test_replacement_needs_stock_and_delivery(pol):
    delivered = pol.today.isoformat()
    assert policies.evaluate_replace(order(delivery_date=delivered), [{"quantity": 2, "stock": 1}], pol)["reason"] == "out_of_stock"
    assert policies.evaluate_replace(order(status="shipped"), [], pol)["reason"] == "not_delivered"


def test_refund_threshold_boundary(pol):
    def refund(amount):
        pay = [{"status": "captured", "amount_paise": amount, "is_duplicate": 1}]
        return policies.evaluate_refund(order(), pay, pol)

    assert refund(500000)["outcome"] == "eligible"          # exactly Rs 5,000
    assert refund(500100)["outcome"] == "pending_review"    # Rs 5,001


def test_refund_reasons(pol):
    captured = {"status": "captured", "amount_paise": 1000, "is_duplicate": 0}
    assert policies.evaluate_refund(order(), [captured], pol)["reason"] == "no_refund_basis"
    assert policies.evaluate_refund(order(return_status="approved"), [captured], pol)["reason"] == "approved_return"
    refunded = {"status": "refunded", "amount_paise": 1000, "is_duplicate": 0}
    assert policies.evaluate_refund(order(), [refunded], pol)["reason"] == "already_refunded"
    failed = {"status": "failed", "amount_paise": 1000, "is_duplicate": 0}
    assert policies.evaluate_refund(order(), [failed], pol)["reason"] == "payment_not_captured"


def test_demo_orders_hit_every_documented_case(ctx):
    cases = {
        ("ORD-1001", "cancel"): "eligible",
        ("ORD-1002", "cancel"): "ineligible",
        ("ORD-1003", "replace"): "eligible",
        ("ORD-1004", "replace"): "ineligible",
        ("ORD-1005", "replace"): "ineligible",
    }
    for (oid, action), outcome in cases.items():
        assert check_eligibility(ctx, oid, action)["outcome"] == outcome


def test_status_check_constraint_rejects_unknown_status():
    conn = build_fixture_db({"customers": [["CUS-9", "Test"]], "orders": []})
    with pytest.raises(Exception):
        add_order(conn, "ORD-9999", "CUS-9", "lost_in_space", [])
