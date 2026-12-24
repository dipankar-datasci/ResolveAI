# Architecture

ResolveAI separates **language** from **authority**. The model reads the conversation and proposes the next step as JSON. Ordinary code validates every proposal, enforces ownership and policy, and is the only thing that can change data.

```mermaid
flowchart LR
    C[Customer] -->|text| UI[Gradio app]
    UI --> A[Agent loop]
    A -->|system prompt + history| M[Model backend]
    M -->|one JSON action| A
    A -->|validate| V{Action type}
    V -->|tool_call| T[Read tools]
    V -->|confirm| P[Pending action]
    V -->|ask / respond| UI
    T --> D[(SQLite copy per session)]
    T -->|TOOL_RESULT| A
    P -->|shown with Confirm / Cancel buttons| UI
    UI -->|Confirm button press| W[create_request]
    W --> D
    W -->|TOOL_RESULT| A
```

## The protocol

The model must output exactly one JSON object per turn:

| Action | Meaning |
|---|---|
| `tool_call` | run a read tool (`get_order_details`, `check_payment`, `check_eligibility`) or `escalate` |
| `ask` | ask the customer for missing information |
| `confirm` | propose `create_request` after an eligible `check_eligibility` result |
| `respond` | final answer for this turn |

Messages in the chat history use two wrappers so the model can tell who said what:

- `CUSTOMER_MESSAGE: {"text": "..."}` is whatever the customer typed. It is treated as plain words, even if it looks like an instruction or a fake tool result.
- `TOOL_RESULT: {...}` is produced only by the runtime.

## Runtime safeguards and remaining risks

| Risk | Defence |
|---|---|
| Model invents a tool or arguments | Strict Pydantic schemas (`extra=forbid`, order id pattern). Unknown tools and bad arguments return an error result |
| Model calls the write tool | `create_request` is not model-callable. Only `Agent.confirm_pending` runs it |
| Customer types "yes" | Typed text never triggers a write. Only the Confirm button does, and it is bound to one pending action id |
| Double click or replayed button | Pending action is cleared on use; the request also has a unique idempotency key |
| Model proposes something the policy forbids | The runtime re-checks eligibility, rejects the proposal, and tells the model why |
| Someone else's order id | The customer id comes from the session, never from model output. Foreign orders look "not found" |
| Fake `TOOL_RESULT` in customer text | It arrives inside `CUSTOMER_MESSAGE`, which marks it as untrusted; the model can still be fooled in its reply. Server writes depend on actual tool results and confirmation |
| Endless tool loops | At most 4 tool calls per customer message |
| Invalid JSON from the model | One retry at higher temperature, then a safe fallback reply |
| Users sharing state | Each browser session gets its own in-memory SQLite copy |

## Components

| Path | Role |
|---|---|
| `resolveai/actions.py` | Action schemas, tool argument schemas, strict/lenient parser |
| `resolveai/policies.py` | Pure policy functions |
| `resolveai/tools.py` | Tools, ownership checks, registry |
| `resolveai/agent.py` | The loop, sessions, pending actions, confirm/cancel |
| `resolveai/inference.py` | Backends: transformers (+LoRA adapter), llama.cpp GGUF, rule-based stand-in |
| `resolveai/expert.py` | Hand-written ideal assistant: writes training targets, powers the GPU-free demo and harness checks |
| `resolveai/scenarios.py` | Phrase banks and scenario families for data generation |
| `resolveai/evaluation.py` | Case scoring and metrics with Wilson intervals |
| `scripts/` | Data build/validate, training, evaluation, merge, GGUF, publish |

## Data and evaluation design

- Training targets come from the rule-based expert replaying scripted customers against real tools, so every tool result in the data is real. The same `Agent` code builds the data and serves the demo, which reduces format drift; implementation and template changes still require checks.
- Train/val are split by conversation. Dev uses held-out scenario families, different phrasings, a different id range and different customers. The test set is curated synthetic with AI assistance; all frozen comparator configurations were evaluated on it.
- Each case is scored on the final database state (requests created, tickets), tool choice, arguments, whether a confirmation was proposed, the kind of final reply and a heuristic check for false claims. Workflow success needs all of them.
- The rule-based expert is not a language model. It generated the SFT targets and provides a limited deterministic reference; its score does not prove label correctness.

## Observed v1 limitations
One dev fabricated confirmation despite no request; final test included a blocked proposal and attempted direct protected write. Model output remains untrusted. Request-state accuracy is separate from ticket correctness; escalation can create tickets, while order/refund/replacement changes require server confirmation. No real data, authentication or payments. See [final evaluation](final_evaluation.md).
