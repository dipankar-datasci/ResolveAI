# Business policies (fictional store)

The numbers live in `configs/policies.yaml`; the rules are implemented in `resolveai/policies.py` and covered by `tests/test_policies.py`. The model never decides any of this.

"Today" is fixed at the date in `fixture_today` so datasets and tests are reproducible.

| Request | Eligible when | Otherwise | Notes |
|---|---|---|---|
| Cancel | order status is `confirmed` or `processing` | `shipped` -> `already_shipped`, `delivered` -> `already_delivered`, `cancelled` -> `already_cancelled` | A successful cancel request marks the order `cancelled` in the simulation |
| Replace (damaged item) | status `delivered`, 0 to 7 days since delivery (inclusive), and every item has stock | not delivered -> `not_delivered`, 8+ days -> `window_expired`, no stock -> `out_of_stock` | Day 7 is allowed, day 8 is not |
| Refund | a verified duplicate charge, or an approved return with a captured payment | no basis -> `no_refund_basis`, already refunded -> `already_refunded`, no captured payment -> `payment_not_captured` | Amount at or below Rs 5,000 -> `eligible`; above -> `pending_review` (staff review, nothing paid out) |
| Any of the above | no other request exists for the same order and action | `request_already_open` | |

Other rules:

- An order that belongs to another customer is reported as `order_not_found`, exactly like a missing order.
- Money is stored in paise (integers) to avoid rounding bugs. Rs 5,000 is `500000`.
- `create_request` runs only after the customer presses Confirm, and is idempotent per pending action.
- `escalate` creates a staff ticket directly. It changes no order or payment, so it needs no confirmation.
