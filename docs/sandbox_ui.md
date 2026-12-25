# ResolveAI — Database-driven demonstration interface (Phase 2)

## Motivation

A reviewer should be able to select an arbitrary demo account, inspect its orders and type their own support request instead of following a fixed demonstration script. The expanded store is a synthetic sandbox, not a production system or real customer database.

## Changes

- `app.py` initializes the expanded sandbox database rather than the original three-customer fixture. Customer options are read from the database. The original `seed_db.py`, policies, prompt, model adapter, evaluation fixtures and evaluation metrics are unchanged.
- `resolveai/sandbox_ui.py` provides an order dashboard and four account-specific optional messages (tracking, cancellation, replacement, refund; neutral fallback if no matching eligible order). The dashboard displays order ID, product, status and order date, scoped to the active server-side session. It is refreshed after every transaction. Suggestions use read-only policy checks, not the LLM; they only fill the message input, never submit a write. Users may freely type or edit messages. The model and its existing tools still determine responses when the user submits a message. The simulated date is displayed explicitly.
- The account dropdown is a demo identity selector, not actual login authentication. Every new conversation starts a fresh database clone; mutations are isolated. Switching the demo account resets the conversation. Old connections are closed when replaced or evicted. Callbacks use one shared concurrency group with one active callback, trading throughput for simpler session-state management in this research demo. This is not a production multi-user scalability guarantee. Expired sessions hide action buttons and clear stale order details.
- `scripts/build_zerogpu_bundle.py` includes both new runtime modules. It also preserves the previous ZeroGPU fix (`torch_device="cpu"` during PEFT adapter load), which had been applied to the live bundle but was missing from the uploaded builder source. The builder avoids repeating the privacy notice. BF16 remains distinct from the original NF4 evaluation configuration.

## Verification

Phase 1 was verified on the author's Windows laptop: eight new database tests passed, and the full test suite passed 67 tests (10.56 seconds).

Phase 2: in a separate CPU workspace assembled from uploaded modules and earlier auxiliary project files, all 13 focused tests passed (8 database + 5 presentation/callback). The five new tests verify that every account's dashboard and suggestions use its own orders, suggestion eligibility, refreshed order status after cancellation, escaping, empty account views, account switching, expired callbacks and confirmation output. A minimal Gradio update stand-in tests callback return shapes and state; it does not render a real UI. Rule-based inference verifies the interaction path, not LLM generalization. The updated deployment bundle was built and its Python syntax checked; no GPU inference was performed.

Run locally from the project root:

```powershell
python -m unittest discover -s tests -p 'test_sandbox*.py' -v
python -m pytest tests/ -q
$env:RESOLVEAI_BACKEND = "rules"
python app.py
```

Expected (assuming previous tests unchanged): 13 focused and 72 total tests. Open `http://localhost:7860`, choose CUS-078, inspect the ten orders, and send a freely typed tracking message using an order ID shown in the table. Test cancellation and confirm that only after clicking Confirm the matching table row becomes Cancelled and the request count increments. Switch to a different customer and verify the previous orders and activity are cleared. Use New conversation to reset the simulation. Test light and dark themes and small-screen scrolling.

## Limitations and next steps

The actual Gradio browser rendering and local full regression suite still need author verification. Do not redeploy yet. Quota/runtime errors, stale confirmation edge cases, model-generated false claims and id-only ambiguity are not solved by expanding the customer database. The next phase will harden failure handling and confirmation, and evaluate the fine-tuned model on a separate robustness benchmark. Do not attribute the original held-out NF4 success rate to this expanded BF16 deployment, or treat account count as model accuracy.
