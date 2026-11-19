# Results overview: all agents on held-out questions

Scenario IDs and scores only. These are mean closeness scores on the 32 questions that no method was tuned on: 13 validation and 19 test. Last updated 2026-11-19.

| Agent | Model | Validation (13) | Test (19) | **Both (32)** |
|---|---|---|---|---|
| **Our agent** | Claude Sonnet 5 | 0.581 | 0.585 | **0.583** |
| Stirrup | Claude Opus 5 | 0.577 | 0.374 | 0.456 |
| Stirrup | Claude Sonnet 5 | 0.403 | 0.458 | 0.436 |
| **Our agent, all small-model fixes** | **Qwen 3.5 9B** | 0.421 | 0.433 | **0.428** |
| Our agent, earlier best | Qwen 3.5 9B | 0.297 | 0.380 | 0.346 |
| Our agent, Qwen's own tags | Qwen 3.5 9B | 0.238 | 0.277 | 0.261 |
| Stirrup | Qwen 3.5 9B | 0.217 | 0.234 | 0.227 |

## What is statistically solid

Paired sign-flip tests on per-question means over all 32 questions:

| Comparison | Scores | p |
|---|---|---|
| Our agent (Sonnet 5) vs stirrup (Opus 5) | 0.583 vs 0.456 | **0.036** |
| Our agent (Sonnet 5) vs stirrup (Sonnet 5) | 0.583 vs 0.436 | **0.025** |
| Our agent (Qwen 9B, all fixes) vs stirrup (Qwen 9B) | 0.428 vs 0.227 | **0.010** |
| Our agent (Qwen 9B, all fixes) vs stirrup (Opus 5) | 0.428 vs 0.456 | 0.62 (tie) |
| Our agent (Qwen 9B, all fixes) vs stirrup (Sonnet 5) | 0.428 vs 0.436 | 0.91 (tie) |

- **On the same model, our agent beats stirrup.** That holds for Claude Sonnet 5 and for Qwen 3.5 9B.
- **Our agent on a 9B open model ties stirrup on Opus 5 and Sonnet 5,** at about $0.01 per question.

## Notes

- **Runs:** our agent was run twice per question. Stirrup was run once per question by the mentor, so its numbers swing between splits: Opus 5 scored 0.577 on validation and 0.374 on test.
- **Tags:** every Qwen row except "Qwen's own tags" answers from tags that Sonnet 5 made once for all 1,076 notes.
- **Kind B:** 7 of the 19 test questions are kind B, whose answer keys no reading of the question reproduces: 2, 7, 32, 34, 42, 58 and 64. On the other 12 test questions:

  | Agent | Model | Score (12) |
  |---|---|---|
  | Our agent | Claude Sonnet 5 | 0.680 |
  | Our agent, all small-model fixes | Qwen 3.5 9B | 0.533 |
  | Stirrup | Claude Sonnet 5 | 0.520 |
  | Stirrup | Claude Opus 5 | 0.409 |
  | Stirrup | Qwen 3.5 9B | 0.258 |

- **Mentor's 9 models:** stirrup's mean over all 9 of them on test is 0.418, one run each.
- **Test-set reuse:** the test split was used for several Qwen setups; all of them are reported here or in the linked docs.

## Details

- Sonnet 5 setup and the first test run: [results-2026-11-15-final-test.md](results-2026-11-15-final-test.md)
- Qwen 3.5 9B, first round, with thinking on and off: [results-2026-11-18-qwen-small-model.md](results-2026-11-18-qwen-small-model.md)
- Qwen 3.5 9B small-model fixes and the final test: [small-model-improvements-2026-11-18.md](small-model-improvements-2026-11-18.md)
- Research behind the small-model fixes: [research-small-model-methods-2026-11-18.md](research-small-model-methods-2026-11-18.md)
