# ResolveAI — Support operations interface

## Goal

Make the demonstration resemble an operations product rather than a collection of generic chatbot cards. Reviewers can enter arbitrary supported requests and compare responses to the actual session's simulated data. This remains a research sandbox, not commercial production software.

## Implementation

- `app.py`: compact, flat application header, persistent customer selector, two-column support desk, teal/graphite visual system, light/dark modes, and responsive layout. The active backend is always visible; customer switching and New conversation reset the session. The conversation is not pushed below an order table. The four account-specific suggestions remain optional input shortcuts.
- **Support desk:** chat, approval/dismissal, request and ticket activity, recent tool trace.
- **Order records:** a read-only account-scoped view of order status, ordered/shipped/delivered/expected dates, return status, payment amounts/status/duplicate flags and ordered-product inventory. All rows come from the active server-side SQLite session. After a successful confirmed cancellation, the next render reflects the committed status. No records are exposed from another account by these views. The demo customer selector is not real login authentication.
- **Policy reference:** cancellation statuses, replacement window, refund threshold and simulated date from the loaded policy object, plus the existing server-side confirmation and ownership requirements. Links to project documentation and evaluation results. No fabricated analytics or real transaction claims.
- Style uses system fonts and native Gradio components, no external assets or new dependencies. The existing Phase 2 ZeroGPU bundle builder already includes both changed runtime modules. The model, tools, schema, policy configuration, original fixtures and training/evaluation data are not modified.

## Validation

In the separate CPU workspace, all 15 focused tests passed (8 database, 5 earlier UI data/callback checks, and 2 additional evidence/policy tests). The earlier callback tests use a minimal Gradio update stand-in and the rule-based backend, not the actual Gradio browser or LLM. Python source syntax and a fresh deployment bundle build are checked separately. Actual visual rendering/full regression and cloud inference must be verified by the project author. No additional GPU training was performed.

## Remaining work

The screenshot supplied before this redesign shows the rule backend repeating an intent clarification for an ambiguous follow-up. This is a language-understanding limitation, not a CSS problem; fine-tuned inference and separate robustness tests are still required. GPU quota handling, post-write response failures, stale confirmation edge cases, concurrency/scalability and real authentication are outside this visual update. Do not claim production readiness or that the expanded app achieves the original NF4 benchmark score.
