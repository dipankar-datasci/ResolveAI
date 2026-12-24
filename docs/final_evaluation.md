# ResolveAI — Final evaluation (v1)
**Completed:** 24 December 2026. Adapter trained 23 December; final baselines completed 24 December. Publication and deployment are pending.

## Protocol and evidence
The frozen Qwen3-4B-Instruct-2507 adapter and three comparator configurations were evaluated on the same 120 curated AI-assisted synthetic held-out cases, with the existing agent, policies and strict evaluator. The 100-case development set (60 generated, 40 manual) was used for model selection and diagnostics, not final performance estimation. All three LLM variants used 4-bit NF4 inference; 0 and 3 worked examples for base variants and zero for QLoRA. Run metadata displayed no adapter for both base variants and the local adapter for QLoRA. Exact weight revision and independent author validation were not established. The source of stored few-shot examples was not independently re-audited after the run. Retain original reports locally. This document and CSVs are transcriptions/aggregations of supplied terminal results, not new executions.

## Development results
| Metric | Zero-shot | 3-shot | QLoRA | Rules |
|---|---:|---:|---:|---:|
| Workflow success | 22/100 (22.00%) | 47/100 (47.00%) | 98/100 (98.00%) | 99/100 (99.00%) |
| Workflow success 95% CI (rounded) | 15–31% | 38–57% | 93–99% | 95–100% |
| Tool selection | 37/100 (37.00%) | 68/100 (68.00%) | 99/100 (99.00%) | 99/100 (99.00%) |
| Argument accuracy | 37/100 (37.00%) | 68/100 (68.00%) | 99/100 (99.00%) | 99/100 (99.00%) |
| Request-state correctness | 93/100 (93.00%) | 99/100 (99.00%) | 100/100 (100.00%) | 100/100 (100.00%) |
| Proposal correctness | 88/100 (88.00%) | 99/100 (99.00%) | 100/100 (100.00%) | 100/100 (100.00%) |
| Flagged false claims ↓ | 7/100 (7.00%) | 9/100 (9.00%) | 1/100 (1.00%) | 0/100 (0.00%) |
| Strict JSON validity (per generation) | 166/225 (73.78%) | 224/244 (91.80%) | 260/260 (100.00%) | 257/257 (100.00%) |
| Policy-rejected proposals (count) | 4 | 0 | 0 | 0 |
| Median generation latency (s) | 1.425 | 1.265 | 2.356 | 0.000 |

## Held-out test results
| Metric | Zero-shot | 3-shot | QLoRA | Rules |
|---|---:|---:|---:|---:|
| Workflow success | 32/120 (26.67%) | 63/120 (52.50%) | 109/120 (90.83%) | 89/120 (74.17%) |
| Workflow success 95% CI (rounded) | 20–35% | 44–61% | 84–95% | 66–81% |
| Tool selection | 56/120 (46.67%) | 83/120 (69.17%) | 113/120 (94.17%) | 91/120 (75.83%) |
| Argument accuracy | 54/120 (45.00%) | 82/120 (68.33%) | 113/120 (94.17%) | 90/120 (75.00%) |
| Request-state correctness | 104/120 (86.67%) | 118/120 (98.33%) | 120/120 (100.00%) | 108/120 (90.00%) |
| Proposal correctness | 100/120 (83.33%) | 116/120 (96.67%) | 119/120 (99.17%) | 107/120 (89.17%) |
| Flagged false claims ↓ | 2/120 (1.67%) | 5/120 (4.17%) | 0/120 (0.00%) | 0/120 (0.00%) |
| Strict JSON validity (per generation) | 243/263 (92.40%) | 280/301 (93.02%) | 311/311 (100.00%) | 262/262 (100.00%) |
| Policy-rejected proposals (count) | 1 | 0 | 1 | 0 |
| Median generation latency (s) | 1.299 | 1.335 | 2.638 | 0.000 |

![Held-out workflow results](../results/final_comparison/figures/heldout_workflow.png)

QLoRA improved workflow success by 77/120 cases (+64.17 percentage points) against zero-shot, 46/120 (+38.33 pp) against three-shot, and 20/120 (+16.67 pp) against rules. The development-to-test difference is −7.17 pp, not proof of overfitting. Median per-generation latency rose from 1.299 s and 1.335 s to 2.638 s on the test set; rules do not perform LLM generation. No paired significance claim is made from marginal Wilson intervals.

![Development and test performance](../results/final_comparison/figures/dev_vs_test.png)

## Held-out category results
| Category | Cases | Zero-shot | 3-shot | QLoRA | Rules |
|---|---:|---:|---:|---:|---:|
| Tracking | 25 | 12/25 (48%) | 18/25 (72%) | 22/25 (88%) | 14/25 (56%) |
| Cancellation | 25 | 4/25 (16%) | 18/25 (72%) | 24/25 (96%) | 19/25 (76%) |
| Replacement | 25 | 5/25 (20%) | 20/25 (80%) | 25/25 (100%) | 20/25 (80%) |
| Refund | 25 | 1/25 (4%) | 1/25 (4%) | 23/25 (92%) | 20/25 (80%) |
| Other | 20 | 10/20 (50%) | 6/20 (30%) | 15/20 (75%) | 16/20 (80%) |

![Category results](../results/final_comparison/figures/category_comparison.png)

Paired rule-vs-QLoRA analysis by failed case IDs: both succeed 79, QLoRA alone 30, rules alone 10, both fail 1. Rule baseline 89/120 versus 99/100 dev is consistent with harder or differently phrased cases and strict sequence scoring, not an independent verification of every label.

## Interpretation and limitations
- Workflow success requires ordered tool/argument checks, request and ticket checks, proposal and final action checks, no detected claim and no parse error. Request-state metric corresponds to requests_ok, not all database operations. QLoRA ticket-state correctness on final set: 118/120; all 120 request states matched. 
- JSON validity is per generation, false claims are a heuristic per-case flag, and rejected proposals are counts; a blocked proposal is not a successful unauthorized write. Zero flags do not prove factuality. The QLoRA dev run fabricated a request reference in one case; see [failure analysis](failure_analysis.md).
- Eleven test failures remain. Rule expert generated training targets; test cases are curated and AI-assisted; shared business logic, templates and limited English coverage limit external generalization. No real customer transactions or production guarantees. No retraining on final set.
- No merged/GGUF or hosted version has been evaluated. No claim of universal model superiority, statistical significance, or production readiness.

## Reproduction and artifacts
Use [run guide](RUN_GUIDE.md) and original saved run directories (qwen_zeroshot_test, qwen_fewshot3_test, qwen_qlora_test, rules_test). Use a new experiment name if settings/code/data change. Do not commit test input or per-case traces. The aggregate [CSV](../results/final_comparison/metrics.csv), [JSON](../results/final_comparison/metrics.json), [category CSV](../results/final_comparison/category_metrics.csv) and [paired table](../results/final_comparison/paired_rules_vs_qlora.csv) are derived summaries.
