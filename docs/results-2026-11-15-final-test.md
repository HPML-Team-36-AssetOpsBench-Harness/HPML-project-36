# Final test results, 2026-11-15

Scenario IDs and scores only. This is the one-time test run (plan step 5) of the setup chosen in [results-2026-11-15-step3.md](results-2026-11-15-step3.md). Nothing was tuned on the test scenarios, and the method is now frozen.

## Summary

- **On the 19 test scenarios, our method with Claude Sonnet 5 scores 0.585 mean closeness.** Stirrup scores 0.458 with Sonnet 5, 0.374 with Opus 5 and 0.418 averaged over its 9 models.
- **On the 12 test scenarios whose answer keys match their questions, ours scores 0.680.** Stirrup scores 0.520 with Sonnet 5 and 0.409 with Opus 5.
- **Scheme examples help on unseen questions too:** without them, ours scores 0.542 (all 19) and 0.610 (12). Validation had shown the same direction.
- **Same model:** our method adds +0.13 over stirrup Sonnet on all 19, and +0.16 on the 12.

## Mean closeness on the test split

| Setup | All 19 | Without kind B (12) | Kind B (7) |
|---|---|---|---|
| Stirrup, Opus 5 (1 run) | 0.374 | 0.409 | 0.314 |
| Stirrup, Sonnet 5 (1 run) | 0.458 | 0.520 | 0.351 |
| Stirrup, mean of 9 models | 0.418 | 0.458 | 0.348 |
| Ours, Sonnet 5, without scheme examples (2 runs) | 0.542 | 0.610 | 0.426 |
| **Ours, Sonnet 5, final setup (2 runs)** | **0.585** | **0.680** | 0.422 |

- **Kind B:** the 7 scenarios whose answer keys no reading of the question reproduces (2, 7, 32, 34, 42, 58, 64). Their scores are partial credit from the closeness metric. No method solves them.
- **Run to run:** ours varies. The final setup's two runs scored 0.609 and 0.561 on all 19, and 0.718 and 0.642 on the 12. The setup without scheme examples scored 0.500 and 0.584. Stirrup's numbers are single runs.
- **Exact matches (strict passes, out of 19):** final setup 4 and 3 per run, without scheme examples 2 and 3, stirrup Opus 0, stirrup Sonnet 2.

## Per scenario

| Scenario | Kind | Stirrup Opus 5 | Stirrup Sonnet 5 | Ours, without scheme | Ours, final |
|---|---|---|---|---|---|
| 2 | B | 0.85 | 0.85 | 0.85 | 0.85 |
| 3 |  | 0.52 | 0.53 | 1.00 | 1.00 |
| 7 | B | 0.47 | 0.46 | 0.60 | 0.59 |
| 9 |  | 0.46 | 0.29 | 0.37 | 0.70 |
| 15 |  | 0.90 | 0.90 | 0.83 | 0.83 |
| 16 | A | 0.31 | 0.31 | 0.38 | 0.31 |
| 18 |  | 0.21 | 0.21 | 0.75 | 0.72 |
| 24 |  | 0.25 | 0.25 | 0.62 | 0.75 |
| 32 | B | 0.00 | 0.00 | 0.00 | 0.00 |
| 34 | B | 0.59 | 0.59 | 0.61 | 0.61 |
| 41 |  | 0.12 | 0.11 | 1.00 | 1.00 |
| 42 | B | 0.20 | 0.20 | 0.73 | 0.70 |
| 43 |  | 0.54 | 0.66 | 0.48 | 0.51 |
| 46 |  | 0.50 | 1.00 | 0.56 | 1.00 |
| 47 |  | 0.97 | 0.86 | 0.87 | 0.87 |
| 52 |  | 0.00 | 1.00 | 0.00 | 0.00 |
| 58 | B | 0.06 | 0.33 | 0.17 | 0.18 |
| 64 | B | 0.03 | 0.03 | 0.03 | 0.02 |
| 65 |  | 0.13 | 0.13 | 0.45 | 0.45 |

Our scores are means of 2 runs.

## Setup

Both setups use the following, identical apart from the scheme examples:
- Claude Sonnet 5 for tagging (done once for all 1,076 notes) and for answering.
- The guidelines and the term report in the code writer.
- The exact-key check, the tags check and 2 explore rounds.

Run with `evaluation/run_final.py`, with and without `--scheme-examples`.

**The first attempt was interrupted.** The API key reached its usage limit, so 29 of each setup's 38 runs failed. The 9 runs that had finished were kept. The missing runs were then completed with the identical setup (runs `final_sonnet_*_p2` and `_p3`), and the failed rows were dropped. Every scenario has exactly 2 successful runs per setup.

## Comparison with validation

| | Validation (13) | Test (19) | Validation without unclear (11) | Test without kind B (12) |
|---|---|---|---|---|
| Stirrup, Opus 5 | 0.577 | 0.374 | 0.604 | 0.409 |
| Stirrup, Sonnet 5 | 0.403 | 0.458 | 0.434 | 0.520 |
| Ours, Sonnet 5, final setup | 0.581 (before the tags check) | 0.585 | 0.629 | 0.680 |

- **Ours:** it held up on unseen questions: 0.581 on validation, 0.585 on test.
- **Stirrup:** its single runs swing a lot between splits. Opus went from 0.577 to 0.374 and Sonnet from 0.403 to 0.458, which is why we report the 9-model mean too.

## Cost

The final test cost $11.23 at list price ($5.51 with scheme examples, $5.72 without), including the interrupted attempt. Total for steps 1 to 3 plus the test is about $85 by our estimates. The key's limit was reached earlier than these estimates suggest, so the real bill may be somewhat higher.
