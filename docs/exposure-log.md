# Exposure log

Record every time someone looks at scenario content, so we can state honestly which scenarios are held out. IDs only, never content.

| Date | Who | Scenario IDs | What was seen (question / manifest / answer / trajectory) | Why |
| --- | --- | --- | --- | --- |
| up to 2026-11-13 | Alex, with an AI coding tool (mentor-approved) | 1–65 (all 64) | question, answer, existing big-model trajectories; the analyst also read the expert annotations behind the answers | Failure diagnosis (all 64 scenarios), before the split was frozen. No scenario is untouched; the harness itself never reads the annotations. |
| 2026-11-13 | Alex, with an AI coding tool | 1, 10, 31, 36, 44, 51, 54 (train) | question, answer, harness outputs | Harness pilot (H1, per-question and label-once) and GEPA training feedback |
| 2026-11-13 | GEPA evaluator (code) | 5, 6, 12, 13, 14, 19, 25, 27, 53, 55, 56, 57, 63 (val) | answers used by the scorer for candidate selection; aggregate scores seen | GEPA validation (H2) |
| 2026-11-15 | Alex, with an AI coding tool | 1–65 (all 64) | re-read the failure-analysis table (question gist, answers, model answers) | Sorting the question/answer mismatches into kind A and kind B for planning |
| 2026-11-15 | Alex, with an AI coding tool | 5, 6, 12, 13 (val) | answer values in a run-summary file, seen while checking its format | Score breakdown by kind; all other figures were computed by script, scores only |
| 2026-11-15 | Alex, with an AI coding tool | 5, 6, 12, 13, 14, 19, 25, 27, 53, 55, 56, 57, 63 (val); 1, 8, 10, 11, 17, 20, 21, 22, 23, 26, 28, 30, 31, 33, 36, 37, 38, 40, 44, 49, 50, 51, 59 (train) | harness answers and scores; scorer used the answers | Step 1 measurement on Claude Sonnet 5 (results-2026-11-15-step1.md) |
| 2026-11-15 | Alex, with an AI coding tool | 1, 8, 10, 11, 17, 20, 21, 22, 23, 26, 28, 30, 31, 33, 36, 37, 38, 40, 44, 49, 50, 51, 59 (train) | questions of 23, 30, 36; per-key answers and harness outputs for all 23 (error diagnosis); answers used by the GEPA scorers | Step 2: diagnosis on training, GEPA on term edits and counting rules, ablations |
| 2026-11-15 | Alex, with an AI coding tool | 5, 6, 12, 13, 14, 19, 25, 27, 53, 55, 56, 57, 63 (val) | harness answers and per-scenario scores; scorer used the answers | Step 2 validation runs and free checks (accept or reject only) |
| 2026-11-15 | Alex, with an AI coding tool | 1, 8, 10, 11, 17, 20, 21, 22, 23, 26, 28, 30, 31, 33, 36, 37, 38, 40, 44, 49, 50, 51, 59 (train) | questions of 1, 8, 11, 17, 22, 28, 30, 31, 33, 36, 37, 44, 51, 59; per-key answers and harness outputs (error diagnosis); answers used by free re-scoring | Step 3: diagnosis on training, free checks of tag edits, nested spans and voting, tags-check and review runs (results-2026-11-15-step3.md) |
| 2026-11-15 | Alex, with an AI coding tool | 5, 6, 12, 13, 14, 19, 25, 27, 53, 55, 56, 57, 63 (val) | aggregate scores only; the scorer used the answers | Step 3 voting check and tags-check runs on 14 and 57 (accept or reject only) |
