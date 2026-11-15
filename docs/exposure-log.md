# Exposure log

Record every time someone looks at scenario content, so we can state honestly which scenarios are held out. IDs only, never content.

| Date | Who | Scenario IDs | What was seen (question / manifest / answer / trajectory) | Why |
| --- | --- | --- | --- | --- |
| Before 2026-11-15; exact historical dates incomplete | Team, as reported in the project discussion | 1–61, 63–65 | Historical question, answer and trajectory inspection; retrospective entry, not a contemporaneous access log | Benchmark failure analysis; all available scenarios must be treated as previously exposed |
| 2026-11-14–15 | Yifan's experiment pipeline | 1–61, 63–65 | Questions/data supplied to original Stirrup; reference answers read after inference for scoring; output artifacts reviewed | API baseline, environment recovery and separate longer-budget completion recovery |

| up to 2026-11-13 | Alex, with an AI coding tool (mentor-approved) | 1–65 (all 64) | question, answer, existing big-model trajectories; the analyst also read the expert annotations behind the answers | Failure diagnosis (all 64 scenarios), before the split was frozen. No scenario is untouched; the harness itself never reads the annotations. |
| 2026-11-13 | Alex, with an AI coding tool | 1, 10, 31, 36, 44, 51, 54 (train) | question, answer, harness outputs | Harness pilot (H1, per-question and label-once) and GEPA training feedback |
| 2026-11-13 | GEPA evaluator (code) | 5, 6, 12, 13, 14, 19, 25, 27, 53, 55, 56, 57, 63 (val) | answers used by the scorer for candidate selection; aggregate scores seen | GEPA validation (H2) |
| 2026-11-15 | Qwen integration evaluator | 1, 10, 31, 36, 44, 51, 54 (train); 5, 6, 12, 13, 14, 19, 25, 27, 53, 55, 56, 57, 63 (val) | Original stored baseline outputs rescored by code; questions/answers loaded only for selected partitions. Train1 used for execution debugging; validation5 input request aborted before any answer/score was observed | Scorer parity and pre-validation integration debugging; no test inference |
| 2026-11-15 | Qwen H1/GEPA runtime and evaluator | 1, 10, 31, 36, 44, 51, 54 (train pool); 5, 6, 12, 13, 14, 19, 25, 27, 53, 55, 56, 57, 63 (val) | H1 and GEPA seed evaluated on validation13; answers accessed only by scoring. GEPA sampled train44 for reflection feedback and one candidate comparison. Frozen question-blind tags shared across1076 records | Bounded hybrid Qwen/GPT harness pilot; one proposal discarded on training tie, seed retained; no test inference |
