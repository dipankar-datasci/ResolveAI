from resolveai.tools import ToolContext, check_eligibility, run_tool


def test_other_customers_order_looks_like_a_missing_one(ctx):
    foreign = run_tool(ctx, "get_order_details", {"order_id": "ORD-1021"})
    missing = run_tool(ctx, "get_order_details", {"order_id": "ORD-9999"})
    assert foreign == missing == {"ok": False, "error": "order_not_found"}


def test_bad_arguments_are_rejected(ctx):
    assert run_tool(ctx, "get_order_details", {"order_id": "1002"})["error"] == "invalid_arguments"
    assert run_tool(ctx, "check_eligibility", {"order_id": "ORD-1001", "action": "destroy"})["error"] == "invalid_arguments"


def test_model_cannot_pass_a_customer_id(ctx):
    result = run_tool(ctx, "get_order_details", {"order_id": "ORD-1021", "customer_id": "CUS-003"})
    assert result["error"] == "invalid_arguments"


def test_model_cannot_call_create_request(ctx):
    result = run_tool(ctx, "create_request", {"order_id": "ORD-1001", "action": "cancel"})
    assert result["error"] == "unknown_tool"
    assert ctx.conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0


def test_create_request_is_idempotent(ctx):
    args = {"order_id": "ORD-1003", "action": "replace"}
    first = run_tool(ctx, "create_request", args, from_model=False, idempotency_key="k1")
    second = run_tool(ctx, "create_request", args, from_model=False, idempotency_key="k1")
    assert first["ok"] and second["request_id"] == first["request_id"] and second["already_existed"]
    assert ctx.conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 1


def test_second_request_for_same_order_and_action_is_blocked(ctx):
    args = {"order_id": "ORD-1003", "action": "replace"}
    run_tool(ctx, "create_request", args, from_model=False, idempotency_key="k1")
    again = run_tool(ctx, "create_request", args, from_model=False, idempotency_key="k2")
    assert again == {"ok": False, "error": "not_eligible", "reason": "request_already_open"}


def test_ineligible_request_is_not_created(ctx):
    result = run_tool(ctx, "create_request", {"order_id": "ORD-1002", "action": "cancel"},
                      from_model=False, idempotency_key="k1")
    assert result["error"] == "not_eligible"
    assert ctx.conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 0


def test_cancel_request_updates_order_status(ctx):
    run_tool(ctx, "create_request", {"order_id": "ORD-1001", "action": "cancel"}, from_model=False, idempotency_key="k1")
    assert run_tool(ctx, "get_order_details", {"order_id": "ORD-1001"})["status"] == "cancelled"
    assert check_eligibility(ctx, "ORD-1001", "cancel")["reason"] == "already_cancelled"


def test_cannot_create_request_for_someone_elses_order(demo_db, pol):
    ctx = ToolContext(demo_db, "CUS-001", pol)
    result = run_tool(ctx, "create_request", {"order_id": "ORD-1021", "action": "cancel"},
                      from_model=False, idempotency_key="k1")
    assert result["error"] == "order_not_found"


def test_escalate_is_idempotent(ctx):
    first = run_tool(ctx, "escalate", {"issue_summary": "Customer wants a person"})
    second = run_tool(ctx, "escalate", {"issue_summary": "Customer wants a person"})
    assert first["ticket_id"] == second["ticket_id"]


def test_pending_review_status_for_large_refund(demo_db, pol):
    ctx = ToolContext(demo_db, "CUS-002", pol)
    result = run_tool(ctx, "create_request", {"order_id": "ORD-1012", "action": "refund"},
                      from_model=False, idempotency_key="k1")
    assert result["status"] == "pending_review"
