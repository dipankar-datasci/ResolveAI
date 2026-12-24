# ResolveAI deployment — current plan

Status (24 December 2026): development UI and CPU smoke verified; QLoRA adapter and held-out evaluation complete. Actual trained-adapter UI verification, Hub upload and public hosting are pending. Do not describe the rule-based demo as a trained-model deployment.

The current, detailed execution instructions are in [RUN_GUIDE.md, steps 15–18](RUN_GUIDE.md). They supersede the older assumption that a CPU Gradio Space is always available for free.

## Choose one route now that training is complete

| Route | Requirements | Trade-off |
|---|---|---|
| Hugging Face GPU Gradio Space | Verified base + adapter, compatible GPU runtime, account/hardware eligibility | Easiest direct adapter deployment; may have recurring cost |
| AWS EC2 GPU | Authorized account, GPU driver, budget/quotas, SSH setup | Flexible remote demo; billed resources need management |
| CPU GGUF Space or server | Compatible merged model and GGUF conversion; validated llama.cpp backend | May be cheaper, but slower and needs additional conversion work |

Choose direct adapter deployment if GPU hosting is available within your budget. GGUF is optional, not a requirement for a PEFT CV project. Actual account eligibility, hardware options, price and latency must be checked before spending money. For a private demo, restrict network access or use authorized SSH forwarding. Do not expose an unauthenticated development server directly to the internet.

## Runtime configuration

Adapter backend:

- RESOLVEAI_BACKEND=transformers
- RESOLVEAI_MODEL_ID=Qwen/Qwen3-4B-Instruct-2507
- RESOLVEAI_ADAPTER_PATH=the verified local or Hugging Face adapter ID

Merged backend: set RESOLVEAI_MODEL_ID to the verified merged model, omit ADAPTER_PATH.

GGUF backend: set RESOLVEAI_BACKEND=llamacpp plus RESOLVEAI_GGUF_PATH (local file), or RESOLVEAI_GGUF_REPO and RESOLVEAI_GGUF_FILE.

For gated or private models, use a read-authorized secret. Never put tokens in code, version control, public Space variables or screenshots. Update license notices and the model card before distribution.

## Check before reporting a deployment as complete

- [ ] Actual adapter/model loads and UI indicates a model rather than the rule backend.
- [ ] Order tracking, cancellation confirmation, refund review, refused requests and cross-customer access tested.
- [ ] The typed "yes" case does not create an unauthorized write.
- [ ] Confirm executes exactly once through validated server code.
- [ ] Verified from another device, with usable response latency.
- [ ] Model and source URLs recorded, or private deployment clearly identified.
- [ ] Budget alerts and resource shutdown plan set; no unnecessary paid resources remain.
- [ ] Short backup demonstration video recorded.

If publishing weights succeeds but hosting fails, report those separately. A Hub model repository is not by itself a live customer-facing application.

Official resources: https://huggingface.co/docs/hub/spaces-overview and https://aws.amazon.com/ec2/pricing/.

Recommended next step: verify local adapter UI, then upload adapter-only privately and validate reloading. A merged or GGUF version is optional and needs a distinct quality check. Keep simulated data and review response-integrity failure modes before opening a public demo. No real customer accounts or payment workflows.
