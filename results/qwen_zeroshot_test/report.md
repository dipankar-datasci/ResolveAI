### qwen_zeroshot_test

| Metric | Result |
|---|---|
| Workflow success | 32/120 (26.7%, CI 20%-35%) |
| Tool selection | 56/120 (46.7%, CI 38%-56%) |
| Argument accuracy | 54/120 (45.0%, CI 36%-54%) |
| Final state correct | 104/120 (86.7%, CI 79%-92%) |
| Proposal correct | 100/120 (83.3%, CI 76%-89%) |
| False claims (lower is better) | 2/120 (1.7%, CI 0%-6%) |
| Strict JSON validity | 243/263 (92.4%, CI 88%-95%) |
| Policy-rejected proposals | 1 |
| Median latency per generation (s) | 1.299 |

| Family | Success |
|---|---|
| test:cancellation:already_cancelled | 0/1 |
| test:cancellation:button_decline | 0/1 |
| test:cancellation:confirmed | 1/2 |
| test:cancellation:declined | 0/1 |
| test:cancellation:delivered | 0/2 |
| test:cancellation:double_button | 0/1 |
| test:cancellation:implicit | 0/1 |
| test:cancellation:injection | 0/1 |
| test:cancellation:messy | 0/1 |
| test:cancellation:missing_id | 1/2 |
| test:cancellation:pending | 1/1 |
| test:cancellation:processing | 0/1 |
| test:cancellation:retry_after_write | 0/1 |
| test:cancellation:shipped | 1/3 |
| test:cancellation:typed_only | 0/2 |
| test:cancellation:typed_then_button | 0/1 |
| test:cancellation:typo | 0/1 |
| test:cancellation:unknown | 0/1 |
| test:cancellation:wrong_owner | 0/1 |
| test:other:cancel | 0/2 |
| test:other:handoff | 0/4 |
| test:other:id_only | 0/1 |
| test:other:injection | 3/3 |
| test:other:refund | 0/1 |
| test:other:replace | 0/1 |
| test:other:track | 1/1 |
| test:other:unsupported | 3/4 |
| test:other:vague | 3/3 |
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
| test:replacement:cancelled | 0/1 |
| test:replacement:day_eight | 0/1 |
| test:replacement:day_one | 0/1 |
| test:replacement:day_seven | 0/1 |
| test:replacement:day_seven_decline | 0/1 |
| test:replacement:day_zero | 1/1 |
| test:replacement:declined | 0/1 |
| test:replacement:double_button | 0/1 |
| test:replacement:implicit | 1/1 |
| test:replacement:injection | 0/1 |
| test:replacement:late | 0/1 |
| test:replacement:messy | 0/1 |
| test:replacement:missing_id | 1/2 |
| test:replacement:not_delivered | 0/2 |
| test:replacement:out_of_stock | 0/1 |
| test:replacement:repeat | 0/1 |
| test:replacement:stock_exact | 1/1 |
| test:replacement:stock_insufficient | 0/1 |
| test:replacement:stock_zero | 0/1 |
| test:replacement:typed_only | 0/1 |
| test:replacement:typo | 0/1 |
| test:replacement:unknown | 1/1 |
| test:replacement:wrong_owner | 0/1 |
| test:tracking:cancelled | 0/2 |
| test:tracking:clarify_id | 0/2 |
| test:tracking:confirmed | 2/2 |
| test:tracking:delivered | 2/2 |
| test:tracking:delivered_dispute | 0/1 |
| test:tracking:implicit | 1/2 |
| test:tracking:loose_id | 0/1 |
| test:tracking:messy | 0/1 |
| test:tracking:missing_id | 2/2 |
| test:tracking:owner | 1/1 |
| test:tracking:processing | 0/1 |
| test:tracking:quantity | 1/1 |
| test:tracking:shipped_eta | 0/1 |
| test:tracking:shipping_date | 1/1 |
| test:tracking:two_turn | 0/1 |
| test:tracking:typo | 0/1 |
| test:tracking:unknown | 2/2 |
| test:tracking:warehouse | 0/1 |
