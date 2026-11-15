# Qwen H1 / GEPA integration pilot — 2026-11-15

This experiment reuses teammate branch `harness-label-count` (`307d080`) and the midpoint evidence branch. Executed source: `bc6977a`; configuration and source hashes are in [configuration.json](configuration.json). Teammate Opus results remain in [their report](../../results-2026-11-13.md). This is a separate Qwen experiment line.

## Evaluation and split

Primary metric is the actual upstream `StaticJsonScorer` pass flag, including scenario metadata. Auxiliary closeness and within-1 average over reference keys. The bridge now calls the wrapper rather than a bare comparison helper; synthetic parity checks and reviewing20 stored train/validation baseline outcomes and rescoring completed predictions matched the recorded pass flags. Extra prediction keys are excluded from auxiliary denominators; nonfinite numbers receive no numeric credit. Historical Opus tables were not rewritten.

Reuse the existing seed0 split unchanged: train32 / validation13 / test19. Six known duplicate blocks are kept together; this is not a complete question-family taxonomy. All64 scenarios were previously inspected by the team; test is reserved for later frozen-method evaluation but is not untouched. No test inference ran in this pilot. All scenarios share the same record snapshot; the split evaluates questions, not unseen assets.

## H1 validation

| Method / cohort | Answers returned | Official passes | Mean closeness | Within-1 | Mean question seconds |
|---|---:|---:|---:|---:|---:|
| Original Stirrup, original600s run, all13 validation IDs | 9/13 | 1/13 | 0.3678 | 0.1795 | 393.27 |
| H1, all13 validation IDs | 13/13 | 1/13 | 0.4522 | 0.2821 | 45.42 |
| Original Stirrup, its9 completed IDs | 9/9 | 1/9 | 0.5312 | 0.2593 | 301.37 |
| H1, the same9 IDs | 9/9 | 1/9 | 0.5216 | 0.4074 | 35.05 |

The all13 closeness increase does not establish semantic improvement: on the same9 previously completed scenarios closeness decreased slightly, and strict passes did not improve. The result primarily demonstrates reliable completion under this configuration. These are single stochastic passes; no confidence or significance claim is made. The original baseline failures remain zero-scored; the separate1800s recovery is not substituted here.

H1 question work used16 model attempts for13 scenarios (three additional adapter/repair calls), no question warm-up and one repetition. Each has a600s acceptance deadline, temperature1,8192 output-token cap and explicitly requested `enable_thinking=false`. H1 used237339 input /30574 output tokens; per-attempt input ranged14404–15358 tokens (mean14833.69), including public reference, schema and data summaries. Totals are in [results.json](results.json); this is not a fixed context-length workload. Client execution is serial; remote GPU, dtype, inference backend and server batching are not disclosed. Coordinator: Apple M4,16GiB, macOS26.6.2. No local model inference is involved.

Question timing includes code generation and isolated counting, but excludes annotation, connectivity checks, database setup and debugging. Cold annotation took400.21s /38 calls,362690 input and103424 output tokens. Amortized over these13 questions, annotation alone adds30.79s/question; this is not the total cold pipeline wall time. Reused runs verify the frozen tag/record hashes and make zero fresh annotation calls. No dollar-cost or GPU speedup claim is made; failed requests with no returned usage have unknown billing usage.

## Intervention and integration changes

The original Stirrup source remains unchanged. H1 is the teammate's separate DSPy label-once architecture: fixed public MaintIE guidance tags1076 records once; Qwen writes deterministic counting code over those records/tags. Tagging uses fixed GPT5.4mini (question/answer blind), counting uses Qwen3.8max, and reflection uses GPT5.4mini. This is a hybrid architecture/configuration comparison, not original Stirrup with only a different prompt.

Integration fixes: accept real MCP structured response/envelopes, enforce complete unique record coverage, propagate dedicated CouchDB settings, fail immediately on serial tagging errors while retaining partial progress, validate split/IDs before reads, preserve verbatim question text, and count all attempted model requests under one shared budget. Reused tags and record snapshots are verified across selected train/validation IDs before inference. Generated code runs in a pinned no-network/no-host-mount Docker container with resource limits; generated counting code, counted IDs and record-level evidence remain in private outputs.

Initial Qwen tagging/code-generation attempts timed out. A lower output cap produced executable training1 code after two calls (342.55s, strict false, closeness.7441); an ensuing validation5 request was interrupted before any answer/score. Before observing validation scores, a public synthetic code probe with thinking disabled returned correct code in10.74s; that mode and the inherited seed instructions were then frozen for H1 and GEPA. The earlier thinking-on training result is not included in H1. Chronological settings and limitations are in the .

## Artifacts and privacy

CSV files contain scenario IDs, metrics, timing and attempt counts only. JSON exports contain configuration, hashes, metrics and aggregate usage only. Questions, answers, records, generated scripts, instructions and raw trajectories remain outside Git. A frozen instruction artifact is identified by hash, not published. No expert answer-key annotation file is supplied to the harness.

## GEPA pilot outcome

The optimizer completed one proposal within the original budget: **86 cumulative LM attempts**, including earlier failed/debug requests. No budget extension was used. Train pool:7 IDs; actual sampled training scenario:44, minibatch1. Validation:the same13 IDs. Seed0, one thread, no merge, at most one proposal; nominal metric budget28. The library reports15 metric evaluations, while the metric log has16 invocations (13 seed-validation and3 training invocations, including trace collection). Actual GEPA inference cost was16 task calls plus1 reflection call,511.94s. This is a very small smoke optimization, not a completed full32-training-scenario search.

The seed's independent validation pass had closeness**0.4470**, strict**0/13**. This differs from the standalone H1 pass (0.4522,1/13) despite identical instructions and illustrates run variation. A proposed instruction (`79d1b17f3f`) tied its parent at0 closeness on sampled training scenario44, so GEPA discarded it before full validation. It was not rejected by the count/ID guard. Only the seed received a full validation evaluation. **GEPA retained seed instruction `7ae4e93b51`; no optimized validation improvement was demonstrated.** Do not describe0.4470 as an optimized-candidate score or compare it to standalone H1 as a causal GEPA regression.

Selected program SHA256:`8b47f87df07143d783540ed2f5245f3f33f80a1832ed21d2d7389880ec8911e9`. Raw programs/instructions remain private. [Metric log](gepa-metric-log.json) and [result summary](results.json) contain hashes/IDs/scores/usage only. Validation-selected or validation-observed results do not constitute test evidence.

The cumulative ledger records86 attempts:81 have returned usage evidence (including earlier annotation/probe summaries),5 do not. Reported totals are909406 input /174670 output tokens; the missing5 requests have unknown billing usage. [Cumulative usage](cumulative-usage.json) preserves this distinction. [Power audit](power-audit.json) found no sleep/DarkWake overlap during the final H1/GEPA run; it does not retroactively certify earlier debugging requests.

## What remains

Keep Stirrup as the reference baseline. This pilot supports execution/scoring integration, not improved exact accuracy. Before a larger GEPA experiment, review training coverage and failure types, fix the budget and repetitions in advance, and repeat seed/candidate evaluations under identical settings. Use the unchanged reserved test split only after methods are frozen, with the prior-exposure limitation stated; fresh scenarios would provide stronger generalization evidence. Small-Qwen GPU profiling remains a separate component experiment.
