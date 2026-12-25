# ResolveAI — expanded synthetic store (Phase 1)

## Purpose

The original three-account demo is a convenient regression fixture, but it does not let a reviewer explore a realistic variety of orders. The expanded sandbox is a separate, reproducible in-memory SQLite database for interactive demonstrations. It is not real customer data, a production store, or a new model performance benchmark.

## Design and scope

`resolveai/sandbox.py` adds `open_sandbox_db(seed=20261224)`. It calls the original `open_demo_db()` and adds synthetic records using the existing schema and `add_order()` helper. The original seed module, scenario generator, evaluator, training files, model, prompts, policies and tool schemas are unchanged. The default fixture has:

| Entity | Count |
|---|---:|
| Customers | 100 (3 original + 97 synthetic demo accounts) |
| Products | 50 (8 original + 42 new) |
| Orders | 1,000 (14 original + 986 new) |
| Orders per account | 10 |
| Payments | 1,099 |
| Requests / tickets at initialization | 0 / 0 |

New customers are named `Demo Customer 004` through `Demo Customer 100`; new order IDs range from `ORD-1100` through `ORD-2085`. The existing four-digit order-ID schema is preserved. IDs are local to the sandbox; numeric overlap with training or original benchmark IDs is possible, so this dataset must not be represented as an independent held-out evaluation set. Original order rows are preserved, including known demo IDs. The original simulated date (2027-01-15) and original threshold/window rules are preserved. All new payment amounts are synthetic and derived from per-product fixture prices; these prices are not a new database column. Stock is deterministic for the default seed. Data is generated in memory; there is no separate persistent database file to publish.

## Coverage

Every new customer has examples for cancellation before/after shipping, eligible damaged-item replacement, expired replacement, out-of-stock replacement, duplicate payment, approved high-value return, no refund basis, failed payment and already-refunded payment. The 7/8-day boundary and the Rs 5,000 exact threshold appear in generated accounts. Status distribution for the default seed: confirmed 148, processing 52, shipped 102, delivered 649, cancelled 49. The data is deliberately balanced for demos and policy testing, not sampled from a real store.

Two read-only helpers support later UI changes: `list_customers(conn)` returns account options; `list_customer_orders(conn, customer_id)` returns order details only for the selected account. The UI must obtain that ID from the active server-side session, not from model output. The account selector is a synthetic demo identity switch, not authentication. Session database cloning keeps request state local to a conversation.

## Validation

From the project root with the existing virtual environment:

```powershell
python -m unittest discover -s tests -p test_sandbox_database.py -v
python -m pytest tests/ -q
```

The first command runs eight CPU-only tests covering exact counts and ten orders per user, SQLite integrity and foreign keys, dates and payment relationships, preservation of the original fixtures, reproducibility, all-account order lookup plus cross-account rejection, policy boundary coverage, confirmation/idempotency/session isolation and rejection of direct model write-tool calls. The cancellation test uses the **rule-based** backend; it is not evidence of LLM accuracy. See the tests for exact assertions.

All eight new tests passed in a separate CPU workspace assembled using the uploaded project modules and existing auxiliary project files. They still need to run in the author's actual Windows repository alongside the complete existing test suite.

## Remaining work

The application still points to `open_demo_db()` and fixed `STARTERS`. After local tests pass, integrate the new generator into the app, populate the account dropdown and order table from the database, derive starters from permitted order context, handle quota errors without misreporting committed requests, and include the new module in the deployment bundle. Do not change original research results. Create and evaluate a separate fresh robustness benchmark before claiming broader generalization; the 1,000 sandbox orders alone do not establish accuracy. No GPU inference, live deployment, training or full regression run was performed in this phase.
