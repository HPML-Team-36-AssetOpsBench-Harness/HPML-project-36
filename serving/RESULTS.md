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

## Remaining comparisons

- BF16 with prefix caching, cold and warm, at one client.
- Prefix-cache concurrency sweep and separate profiler evidence.
- FP8 and MTP ablations and the paired validation evaluation.
