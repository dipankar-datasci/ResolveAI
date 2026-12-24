---
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: peft
license: apache-2.0
language:
- en
pipeline_tag: text-generation
tags:
- qlora
- lora
- customer-support
- tool-calling
- synthetic
---

# ResolveLM v1 — QLoRA customer-support workflow adapter

Release candidate, trained locally on 23 December 2026; final evaluation completed 24 December. Hub and live demo URLs are not yet available.

**Base:** [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). Exact trained revision hash was not recorded. **Source:** [ResolveAI](https://github.com/dipankar-datasci/ResolveAI). This is a PEFT adapter, not standalone full model weights. Designed to produce one structured action per turn in the ResolveAI simulated e-commerce runtime. No real customer records, payments or authorization.

## Training
- 3,696 synthetic SFT records; 471 validation, all retained; rule-expert targets, completion-only loss (prompt and padding masked).
- NF4 double quantization, FP16 compute, AdamW cosine, LR 2e-4, seed 42, 2 epochs, 462 optimizer steps, max length 1280, effective batch 16, LoRA r=16, alpha=32, dropout=0.05 on attention and MLP projections.
- AMD Radeon PRO W7900, Windows ROCm, torch 2.9.1+rocm7.2.1, transformers 5.27.1, peft 0.22.0. Single-GPU Trainer compatibility path.
- 33,030,144 / 4,055,498,240 parameters trainable (0.81%); 82 min train runtime; 8.35 GB peak PyTorch allocated VRAM; average train loss 0.033573; final additional validation loss 0.011077. Adapter 132.19 MB (weights only).

## Evaluation
Development 98/100 and held-out 109/120 workflow success (95% Wilson CI 84–95%, rounded). Held-out comparators: Qwen zero-shot 32/120, three-shot 63/120, rules 89/120. Strict JSON 311/311, tool and arguments 113/120 each, request-state 120/120, ticket-state 118/120, proposals 119/120, false-claim heuristic 0/120, one blocked proposal, median generation 2.638 s. These are task-specific curated synthetic benchmarks, not real-world performance. See GitHub documentation for protocol and limitations.

## Usage
Clone the source repository with its runtime dependencies, use a compatible GPU, and restore the published adapter once available (or local trained adapter):
```python
from resolveai.inference import TransformersBackend
backend = TransformersBackend(
    "Qwen/Qwen3-4B-Instruct-2507",
    adapter_path="outputs/resolvelm-qlora/adapter",
)
```
For the full agent, configure RESOLVEAI_BACKEND=transformers, RESOLVEAI_MODEL_ID=Qwen/Qwen3-4B-Instruct-2507 and RESOLVEAI_ADAPTER_PATH to local or verified Hub ID; launch app.py. Illustrative action schema:
```json
{"action":"tool_call","name":"check_eligibility","arguments":{"order_id":"ORD-1001","action":"cancel"}}
```
Don't execute arbitrary generated JSON directly. Run tools and confirmation through server validation.

## Limitations and license
AI-assisted curated English cases, limited policies, rule-expert bias, possible template similarities, strict tool sequence scoring and heuristic false-claim detection. Ambiguous intent, escalation, repeated requests, confirmation context and injection resistance are imperfect. One dev fabricated confirmation; zero flags in final test are not a guarantee. Not for production or sensitive operations. The merged/GGUF/hosted model has not been verified.

Base model's published license is [Apache 2.0](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/main/LICENSE). Proposed adapter release under Apache 2.0 subject to owner approval and retaining applicable notices/license from the actual base revision. The MIT source-code license is separate. Before changing visibility to public, verify the exact cached checkpoint's terms, include required license/attribution notices and verify remote adapter loading.
