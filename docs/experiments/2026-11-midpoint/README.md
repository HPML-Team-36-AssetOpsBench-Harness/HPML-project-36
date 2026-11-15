# Midpoint experiments — November 14–15, 2026

This bundle records completed experiments, not proposed gains. Raw proprietary questions, answers, data and agent trajectories remain outside Git. Tables contain scenario IDs and measurements only. Machine-specific source paths are normalized to logical `local-workspace/` identifiers; those identifiers are not repository paths.

## What is complete

| Collection | Budget / task model | Answers | Upstream `static_json` passes | Stripped-text matches |
|---|---|---:|---:|---:|
| Original selected baseline | 600 s, 30 turns; `tokenrouter/qwen/qwen3.8-max` | 47/64 | 5/64 | 4/64 |
| Targeted completion recovery | 1800 s, 30 turns; same agent/model/prompt/tools | 17/17 | 1/17 | 1/17 |
| Original completed47 + recovery17 | Mixed original/recovery attempts | 64/64 | 6/64 | 5/64 |

The original baseline retains its 15 clean timeouts and two connection errors. Seven environment-affected attempts were excluded using uniform power-state auditing, independently of scores. The longer-budget cohort was fixed to the 17 failures; each received one new attempt, with no retries for incorrect answers. All 64 selected answers have a `finish` call. The combined collection is not a fresh single-pass 1800-second baseline and is not evidence of prompt-optimization improvement.

The GPU component experiment used Qwen2.5-3B-Instruct on one T4 allocation, FP16, contexts128/512/2048, batches1/4, fixed32 output tokens, two warm-ups and five measured repetitions. All18 configurations /90 samples completed without OOM. With cache enabled, eager/SDPA mean-latency ratios show 1.25–1.42× speedups across the tested configurations. This does not measure remote API GPU performance or full small-model agent accuracy.

## Read the evidence

- [Chinese midpoint report](midpoint-report.zh.md)
- [Original API analysis](api-baseline/analysis-report.md), [per-scenario metrics](api-baseline/scenario-metrics.csv), [configuration](api-baseline/configuration.json)
- [Recovery report](completion-recovery/report.md), [summary](completion-recovery/summary.json), [combined metrics](completion-recovery/scenario-metrics.csv)
- [Original selection hashes](api-baseline/selection.json), [combined selection hashes](completion-recovery/combined-selection.json), [original source-artifact hashes](source-artifact-hashes.json)
- [GPU notebook](../../../profiling/qwen/HPML_Qwen_GPU_Profiling.ipynb), [executed copy](../../../profiling/qwen/results-20261114/HPML_Qwen_GPU_Profiling.executed.ipynb), [analysis](../../../profiling/qwen/results-20261114/analysis-report.md), [runtime configuration](../../../profiling/qwen/results-20261114/environment.json)
- [Recorded orchestration and analysis code](../../../scripts/experiments/README.md)

The source hashes identify originals retained outside Git. `SHA256SUMS` files instead cover the committed, path-normalized artifacts. Summary checks cannot independently establish the semantic correctness of proprietary records; authorized reviewers need the external evidence to do that.

## Offline verification

From the repository root, without API credentials, Docker or proprietary inputs:

```bash
python3 scripts/verify_midpoint_artifacts.py
```

Run the recorded tooling's synthetic tests separately using the dependencies documented in its README. No inference is triggered by the verification command.

## Scoring and exposure limits

These API runs used the upstream AssetOpsBench `static_json` evaluator and a separate stripped-text comparison. They did **not** use this repository's `evaluation/score.py`, whose current numeric matcher only handles a scalar. Do not treat these scoring definitions as interchangeable. Confirm the official metric and multi-field answer protocol before GEPA comparisons.

All available scenarios have prior team exposure; [exposure log](../../exposure-log.md). The earlier18-family /32–12–20 draft was superseded by the teammate frozen32/13/19 split with six known near-duplicate blocks; neither is an unexposed test. This historical Qwen API/GPU bundle contains no H1/GEPA comparison. The teammate branch already records separate Opus H1/H2 experiments in [results-2026-11-13.md](../../results-2026-11-13.md); its implementation is now integrated on this continuation branch. Do not combine those Opus results with the Qwen baseline.

## Next decisions

1. Agree on the official scorer, report formatting, shared evaluation budgets, and an honest exposure/test policy. Seek fresh scenarios if available.
2. Review and freeze family groups, split IDs and exposure metadata; do not run GEPA before this review.
3. Complete H1 interpretation and record-level decisions on development data, then compare original agent/H1 at identical budgets.
4. Run a bounded GEPA training/validation experiment after the scorer and H1 adapter work; freeze instructions before evaluation.
5. Connect the measured small-Qwen cache+SDPA configuration to a real agent task before making agent-level performance claims.

Before midpoint submission: assign team roles, supply an accessible dashboard, and verify reviewer access to the repository, report and Colab notebook.
