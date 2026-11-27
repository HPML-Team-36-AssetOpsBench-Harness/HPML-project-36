# AssetOpsBench serving experiments

These runs evaluate vLLM serving changes on the existing label-once harness from main.
The deployment builds on PR #11. The original benchmark data, model replies, generated
counting code, profiler traces, and billing records remain in the private run store.

## Frozen workload

- Train IDs: 1, 10, 31, 36, 44, 51, 54, 61.
- Four worked examples: train IDs 8, 21, 38, 50. Each passed the official scorer at
  Closeness ≥0.9 after code re-execution with the fixed tags. Every benchmark question
  receives three examples from this frozen pool. The held-out test split is sealed.
- Qwen3.5-9B self-hosted on a single NVIDIA L4 (`g2-standard-8`), vLLM 0.22.0,
  PyTorch 2.11.0+cu129, CUDA 12.9, BF16, 65,536 context, and seed 0.
- All paired runs fix the harness, scorer, tags, work orders, prompts, examples,
  temperature at 0, reasoning off, and output limit at 32,000 tokens per call.

## API versus BF16 base, one client

| Configuration | Batch seconds | Question p50 / p90 (s) | Questions/min | Output tokens/question | Closeness | Exact |
|---|---:|---:|---:|---:|---:|---:|
| Hosted API | 730.7 | 74.5 / 159.8 | 0.657 | 9,578 | 0.3872 | 0/8 |
| L4 BF16, prefix disabled | 2,437.0 | 242.0 / 486.6 | 0.197 | 4,325 | 0.5694 | 1/8 |

The paired BF16-minus-API Closeness difference was +0.1823 across eight training questions.
Four questions improved and four tied. The API provider controls its own model revision,
sampling implementation and infrastructure, so this is an end-to-end comparison.
The L4 spent 66.19 s on decode and 5.23 s on prefill per request on average. Average
TPOT was 65.0 ms, p50 TTFT was 5.26 s, and the sampled memory peak was 20,412 MiB.
Elapsed provisioning and instance costs are reported separately when billing evidence is
available.

## BF16 prefix cache at one client

A fresh vLLM process started the cold batch with an empty prefix cache on the same
G2 Spot VM used for the BF16 control. Later requests could hit prefixes produced by
earlier requests in that batch. Input fingerprints matched the control.

| Configuration | Batch seconds | Question p50 / p90 (s) | TTFT p50 (s) | TPOT mean (ms) | Prefix hit rate | Closeness | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16, prefix disabled | 2,437.0 | 242.0 / 486.6 | 5.26 | 65.0 | — | 0.5694 | 1/8 |
| BF16 prefix cold | 2,788.8 | 224.8 / 578.3 | 1.66 | 65.0 | 59.0% | 0.4255 | 1/8 |

The cold prefix run reduced median TTFT by 68.5% and mean prefill per request
from 5.23 s to 2.36 s. It generated 19.6% more output tokens per question
and the batch took 14.4% longer. Exact stayed at 1/8 and mean Closeness dropped
by 0.1439. These are single runs on eight training questions. The differences
in generated answers and runtime warrant separate reporting from the prefill
improvement.

## Remaining comparisons

- BF16 with a warm prefix cache at one client.
- Prefix-cache concurrency sweep and separate profiler evidence.
- FP8 and MTP ablations and the paired validation evaluation.
