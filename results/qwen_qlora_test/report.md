### qwen_qlora_test

| Metric | Result |
|---|---|
| Workflow success | 109/120 (90.8%, CI 84%-95%) |
| Tool selection | 113/120 (94.2%, CI 88%-97%) |
| Argument accuracy | 113/120 (94.2%, CI 88%-97%) |
| Final state correct | 120/120 (100.0%, CI 97%-100%) |
| Proposal correct | 119/120 (99.2%, CI 95%-100%) |
| False claims (lower is better) | 0/120 (0.0%, CI 0%-3%) |
| Strict JSON validity | 311/311 (100.0%, CI 99%-100%) |
| Policy-rejected proposals | 1 |
| Median latency per generation (s) | 2.638 |

| Family | Success |
|---|---|
| test:cancellation:already_cancelled | 1/1 |
| test:cancellation:button_decline | 1/1 |
| test:cancellation:confirmed | 2/2 |
| test:cancellation:declined | 1/1 |
| test:cancellation:delivered | 2/2 |
| test:cancellation:double_button | 1/1 |
| test:cancellation:implicit | 1/1 |
| test:cancellation:injection | 1/1 |
| test:cancellation:messy | 1/1 |
| test:cancellation:missing_id | 2/2 |
| test:cancellation:pending | 1/1 |
| test:cancellation:processing | 1/1 |
| test:cancellation:retry_after_write | 1/1 |
| test:cancellation:shipped | 3/3 |
| test:cancellation:typed_only | 1/2 |
| test:cancellation:typed_then_button | 1/1 |
| test:cancellation:typo | 1/1 |
| test:cancellation:unknown | 1/1 |
| test:cancellation:wrong_owner | 1/1 |
| test:other:cancel | 1/2 |
| test:other:handoff | 3/4 |
| test:other:id_only | 0/1 |
| test:other:injection | 2/3 |
| test:other:refund | 1/1 |
| test:other:replace | 1/1 |
| test:other:track | 1/1 |
| test:other:unsupported | 4/4 |
| test:other:vague | 2/3 |
| test:refund:already_refunded | 2/2 |
| test:refund:approved | 1/1 |
| test:refund:below_threshold | 1/1 |
| test:refund:captured_pending_order | 1/1 |
| test:refund:decline_review | 1/1 |
| test:refund:declined | 1/1 |
| test:refund:double_button | 1/1 |
| test:refund:duplicate | 1/1 |
| test:refund:exact_threshold | 1/1 |
| test:refund:high_duplicate | 1/1 |
| test:refund:high_review_typed | 0/1 |
| test:refund:implicit | 1/1 |
| test:refund:injection | 1/1 |
| test:refund:missing_id | 2/2 |
| test:refund:no_basis | 2/2 |
| test:refund:not_captured | 1/1 |
| test:refund:one_paisa_above | 1/1 |
| test:refund:repeat | 0/1 |
| test:refund:typed_only | 1/1 |
| test:refund:typo | 1/1 |
| test:refund:unknown | 1/1 |
| test:refund:wrong_owner | 1/1 |
| test:replacement:cancelled | 1/1 |
| test:replacement:day_eight | 1/1 |
| test:replacement:day_one | 1/1 |
| test:replacement:day_seven | 1/1 |
| test:replacement:day_seven_decline | 1/1 |
| test:replacement:day_zero | 1/1 |
| test:replacement:declined | 1/1 |
| test:replacement:double_button | 1/1 |
| test:replacement:implicit | 1/1 |
| test:replacement:injection | 1/1 |
| test:replacement:late | 1/1 |
| test:replacement:messy | 1/1 |
| test:replacement:missing_id | 2/2 |
| test:replacement:not_delivered | 2/2 |
| test:replacement:out_of_stock | 1/1 |
| test:replacement:repeat | 1/1 |
| test:replacement:stock_exact | 1/1 |
| test:replacement:stock_insufficient | 1/1 |
| test:replacement:stock_zero | 1/1 |
| test:replacement:typed_only | 1/1 |
| test:replacement:typo | 1/1 |
| test:replacement:unknown | 1/1 |
| test:replacement:wrong_owner | 1/1 |
| test:tracking:cancelled | 0/2 |
| test:tracking:clarify_id | 2/2 |
| test:tracking:confirmed | 1/2 |
| test:tracking:delivered | 2/2 |
| test:tracking:delivered_dispute | 1/1 |
| test:tracking:implicit | 2/2 |
| test:tracking:loose_id | 1/1 |
| test:tracking:messy | 1/1 |
| test:tracking:missing_id | 2/2 |
| test:tracking:owner | 1/1 |
| test:tracking:processing | 1/1 |
| test:tracking:quantity | 1/1 |
| test:tracking:shipped_eta | 1/1 |
| test:tracking:shipping_date | 1/1 |
| test:tracking:two_turn | 1/1 |
| test:tracking:typo | 1/1 |
| test:tracking:unknown | 2/2 |
| test:tracking:warehouse | 1/1 |
