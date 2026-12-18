# Demo orders

`resolveai/seed_db.py` builds this fixed database. In the Gradio app pick the customer, then try the order.

| Customer | Order | State | Good for |
|---|---|---|---|
| CUS-001 Aarav Sen | ORD-1001 | processing | cancel: eligible |
| | ORD-1002 | shipped | track; cancel: already shipped |
| | ORD-1003 | delivered 3 days ago | replacement: eligible |
| | ORD-1004 | delivered 8 days ago | replacement: window expired |
| | ORD-1005 | delivered 2 days ago, item out of stock | replacement: out of stock |
| | ORD-1006 | cancelled, payment refunded | track; cancel: already cancelled; refund: already refunded |
| CUS-002 Meera Das | ORD-1011 | delivered, charged twice | refund: eligible (duplicate charge) |
| | ORD-1012 | delivered, return approved, Rs 69,999 | refund: pending staff review |
| | ORD-1013 | delivered, no return, one payment | refund: no basis |
| | ORD-1014 | delivered, return approved, already refunded | refund: already refunded |
| | ORD-1015 | confirmed | cancel: eligible |
| CUS-003 Rohan Paul | ORD-1021 | shipped | "not found" when asked by another customer |
| | ORD-1022 | delivered 1 day ago | refund: no basis |
| | ORD-1023 | processing, payment failed | refund: payment not captured |

Dates are relative to the fixed `fixture_today` in `configs/policies.yaml`.
