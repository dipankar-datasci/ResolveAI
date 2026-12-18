# ResolveAI model card — DRAFT, not ready to publish

As of 18 December 2026 the candidate tokenizers and CPU runtime are verified, but the model has not been selected or trained. Replace all TODO fields only with recorded values. Add valid Hub YAML metadata after selection (base_model, appropriate license identifier, library_name, language, tags). Do not copy Qwen's license to a Llama or Gemma derivative.

## Model overview

- Model ID: TODO (choose name permitted by the selected base license)
- Base checkpoint and revision: TODO
- Method: QLoRA supervised fine-tuning, 4-bit NF4, completion-only loss
- Intended task: choose and format one customer-support action per turn for a fictional store
- Repository: TODO GitHub URL
- Intended backend: ResolveAI agent, validated tools and deterministic policy engine
- Not a production authorization, authentication, or payment system.

## Training

| Item | Recorded value |
|---|---|
| GPU / VRAM | TODO |
| Model revision | TODO |
| Training / validation records retained after length filtering | TODO |
| LoRA rank / alpha / dropout | Planned 16 / 32 / 0.05; confirm actual |
| Max length / epochs / effective batch size / learning rate | TODO |
| Trainable and total parameters | TODO |
| Total minutes / peak allocated VRAM | TODO |
| Framework versions and seed | TODO |
| Dataset | ResolveAI synthetic prompt/completion data; 3,696 train and 471 val before filtering |

Use `results/train_summary.json` and the actual frozen training config. Report the GPU observed, not the intended capacity. If Gemma's vision tower was omitted, explicitly label the derivative as text-only.

## Measured results

Fill separate development and 120-case final tables for zero-shot, few-shot (if validated) and QLoRA. Report workflow success with numerator/denominator and confidence interval, tool selection, argument accuracy, JSON validity, false claims, request state and median generation latency. Add results for any deployed merged/GGUF version; do not assume equivalent quality.

## Example output

```json
{"action":"tool_call","name":"check_eligibility","arguments":{"order_id":"ORD-1001","action":"cancel"}}
```

Illustrative schema only, not a measured generation. The runtime validates it and returns trusted data.

## Usage

After choosing the base and publishing the adapter, replace the placeholders:

```python
from resolveai.inference import TransformersBackend
backend = TransformersBackend("SELECTED_BASE_MODEL_ID",
                              adapter_path="HF_USERNAME/ADAPTER_REPO")
```

The project code must use the matching model loader and chat template. See the GitHub run guide for launching the full Gradio application.

## Limitations and license

Synthetic English data, small curated AI-assisted test set, rule-expert bias, limited scenarios, heuristic false-claim detection, and simulated authentication. Do not send real customer data or execute real financial transactions using this demonstration.

TODO: include the applicable base license and required notices, attribution, naming and usage restrictions. For Llama derivatives check the Llama model naming requirement and “Built with Llama” notice. For Gemma derivatives verify the Gemma Terms of Use, redistribution notices and applicable use policy. The code license does not supersede any model terms.
