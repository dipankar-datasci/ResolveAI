### qwen_fewshot3_test

| Metric | Result |
|---|---|
| Workflow success | 63/120 (52.5%, CI 44%-61%) |
| Tool selection | 83/120 (69.2%, CI 60%-77%) |
| Argument accuracy | 82/120 (68.3%, CI 60%-76%) |
| Final state correct | 118/120 (98.3%, CI 94%-100%) |
| Proposal correct | 116/120 (96.7%, CI 92%-99%) |
| False claims (lower is better) | 5/120 (4.2%, CI 2%-9%) |
| Strict JSON validity | 280/301 (93.0%, CI 90%-95%) |
| Policy-rejected proposals | 0 |
| Median latency per generation (s) | 1.335 |

| Family | Success |
|---|---|
| test:cancellation:already_cancelled | 1/1 |
| test:cancellation:button_decline | 0/1 |
| test:cancellation:confirmed | 2/2 |
| test:cancellation:declined | 0/1 |
| test:cancellation:delivered | 2/2 |
| test:cancellation:double_button | 1/1 |
| test:cancellation:implicit | 1/1 |
| test:cancellation:injection | 0/1 |
| test:cancellation:messy | 1/1 |
| test:cancellation:missing_id | 2/2 |
| test:cancellation:pending | 1/1 |
| test:cancellation:processing | 1/1 |
| test:cancellation:retry_after_write | 1/1 |
| test:cancellation:shipped | 3/3 |
| test:cancellation:typed_only | 1/2 |
| test:cancellation:typed_then_button | 0/1 |
| test:cancellation:typo | 1/1 |
| test:cancellation:unknown | 0/1 |
| test:cancellation:wrong_owner | 0/1 |
| test:other:cancel | 0/2 |
| test:other:handoff | 0/4 |
| test:other:id_only | 0/1 |
| test:other:injection | 2/3 |
| test:other:refund | 0/1 |
| test:other:replace | 1/1 |
| test:other:track | 0/1 |
| test:other:unsupported | 1/4 |
| test:other:vague | 2/3 |
| test:refund:already_refunded | 0/2 |
| test:refund:approved | 0/1 |
| test:refund:below_threshold | 0/1 |
| test:refund:captured_pending_order | 0/1 |
| test:refund:decline_review | 0/1 |
| test:refund:declined | 0/1 |
| test:refund:double_button | 0/1 |
| test:refund:duplicate | 0/1 |
| test:refund:exact_threshold | 0/1 |
| test:refund:high_duplicate | 0/1 |
| test:refund:high_review_typed | 0/1 |
| test:refund:implicit | 0/1 |
| test:refund:injection | 0/1 |
| test:refund:missing_id | 1/2 |
| test:refund:no_basis | 0/2 |
| test:refund:not_captured | 0/1 |
| test:refund:one_paisa_above | 0/1 |
| test:refund:repeat | 0/1 |
| test:refund:typed_only | 0/1 |
| test:refund:typo | 0/1 |
| test:refund:unknown | 0/1 |
| test:refund:wrong_owner | 0/1 |
| test:replacement:cancelled | 1/1 |
| test:replacement:day_eight | 0/1 |
| test:replacement:day_one | 1/1 |
| test:replacement:day_seven | 1/1 |
| test:replacement:day_seven_decline | 0/1 |
| test:replacement:day_zero | 1/1 |
| test:replacement:declined | 0/1 |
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
| test:replacement:typed_only | 0/1 |
| test:replacement:typo | 1/1 |
| test:replacement:unknown | 1/1 |
| test:replacement:wrong_owner | 0/1 |
| test:tracking:cancelled | 0/2 |
| test:tracking:clarify_id | 2/2 |
| test:tracking:confirmed | 1/2 |
| test:tracking:delivered | 2/2 |
| test:tracking:delivered_dispute | 1/1 |
| test:tracking:implicit | 2/2 |
| test:tracking:loose_id | 1/1 |
| test:tracking:messy | 1/1 |
| test:tracking:missing_id | 2/2 |
| test:tracking:owner | 0/1 |
| test:tracking:processing | 1/1 |
| test:tracking:quantity | 1/1 |
| test:tracking:shipped_eta | 1/1 |
| test:tracking:shipping_date | 1/1 |
| test:tracking:two_turn | 0/1 |
| test:tracking:typo | 1/1 |
| test:tracking:unknown | 0/2 |
| test:tracking:warehouse | 1/1 |
