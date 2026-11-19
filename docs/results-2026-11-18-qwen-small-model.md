# Small-model results: Qwen 3.5 9B, 2026-11-18

Scenario IDs and scores only. We ran our agent and stirrup with Qwen 3.5 9B, a small open model the team could host on a 16–24 GB GPU. The big-model numbers are from [results-2026-11-15-final-test.md](results-2026-11-15-final-test.md). Nothing was tuned on the test scenarios.

**This version replaces an earlier one from the same day.** That version rested on one test run and said the best Qwen setup was on par with stirrup on Opus 5. Since then the best setup has had a second test run and two runs on validation, and that claim no longer holds. The summary below has the corrected picture.

## Summary

- **Our agent with Sonnet 5 beats stirrup on both big models.** Over validation and test together (32 scenarios) it scores **0.583**, against 0.456 for stirrup on Opus 5 (p = 0.036) and 0.436 on Sonnet 5 (p = 0.025).
- **Best small-model setup: 0.346 over the 32 scenarios.** This is our agent with the small-model fixes and thinking on, answering from Sonnet 5's one-time tags.
  - It is below stirrup on Opus 5 (0.456) and on Sonnet 5 (0.436). Over the 32 these gaps are not significant (p = 0.11 and 0.27).
  - On validation alone it is clearly below stirrup on Opus 5: 0.297 against 0.577 (p = 0.005).
  - On test alone it ties stirrup on Opus 5, 0.380 against 0.374. The test split is where stirrup on Opus scored lowest.
- **On the same model, our agent scores above stirrup:** 0.346 against 0.227 over the 32, higher on 16 scenarios and lower on 10 (p = 0.12). It leads on both splits, but the gap is not yet significant.
- **Sonnet's one-time tags carry much of that lead.** With tags Qwen made itself, our agent scores 0.261. That is about level with stirrup on Qwen (0.227, p = 0.64) and 0.09 below the Sonnet-tag version (p = 0.053).
- **Thinking helps only together with the small-model fixes.**
  - Without the fixes, thinking on lowered both agents on test. Stirrup fell from 0.234 to 0.157 and our unchanged agent from 0.286 to 0.145.
  - With the fixes, thinking on raised our agent from 0.261 to 0.346 over the 32 (p = 0.072).
- **Our agent is about 7–13× cheaper per question than stirrup on the same model:** about $0.01 against $0.07–0.09.

**Caveats:**
- **Stirrup's big-model numbers are single runs** from the mentor's baseline, and they swing between splits. Opus 5 scored 0.577 on validation and 0.374 on test.
- **Our Sonnet 5 validation number (0.581) is the scheme setup before the tags check.** The final setup was run on only 2 validation scenarios.
- **The best Qwen setup was first picked on test** as the best of four. Validation agrees that it is our best Qwen setup: 0.297, against 0.190 with thinking off and 0.016 for the unchanged agent.

## What the setups are

- **Frozen:** the final Sonnet setup exactly, with only the answering model swapped to Qwen 3.5 9B. The setup is scheme examples, guidelines, term report, exact-key check, tags check and 2 explore rounds.
- **Adapted:** frozen plus `--robust-code` (commit 9b429c5). It was developed on training only and accepted on validation. It:
  - recovers runnable code from messy replies;
  - accepts a bare answer;
  - gives one extra attempt;
  - asks again with the exact class strings when nothing was counted;
  - asks for short code.
- **Thinking off:** `--reasoning off` (commit cc8797b) sends `reasoning: {enabled: false}`. `reasoning_effort: none` does not turn thinking off on TokenRouter.
- **Tags:** unless marked "Qwen's own tags", our agent answers from the tags Sonnet 5 made once for the 1,076 notes.
- **Stirrup:** the AssetOpsBench stirrup agent with the same model, run one scenario at a time. Its thinking-off runs used a small local patch to the stirrup runner that sends the same switch when `STIRRUP_REASONING_OFF=1` is set. The patch is not committed to AssetOpsBench.

## Validation and test together

| Setup | Validation (13) | Test (19) | Both (32) | Runs per scenario (val / test) |
|---|---|---|---|---|
| Stirrup, Opus 5 | 0.577 | 0.374 | 0.456 | 1 / 1 |
| Stirrup, Sonnet 5 | 0.403 | 0.458 | 0.436 | 1 / 1 |
| **Ours, Sonnet 5** | 0.581 | 0.585 | **0.583** | 2 / 2 |
| Stirrup, Qwen 3.5 9B, thinking off (its better setting) | 0.217 | 0.234 | 0.227 | 1 / 1 |
| Ours frozen, Qwen 3.5 9B, thinking off | 0.016 | 0.286 | 0.177 | 1 / 2 |
| Ours adapted, Qwen 3.5 9B, thinking off | 0.190 | 0.310 | 0.261 | 1 / 2 |
| **Ours adapted, Qwen 3.5 9B, thinking on** | 0.297 | 0.380 | **0.346** | 2 / 2 |
| Ours adapted, Qwen 3.5 9B, thinking on, Qwen's own tags | 0.238 | 0.277 | 0.261 | 2 / 2 |

The two test runs of the best Qwen setup scored 0.441 and 0.319, and its two validation runs 0.325 and 0.268.

## Paired tests

The tests use per-scenario means with a two-sided sign-flip test. It is exact for validation and test separately, and uses 400,000 random flips for both together.

| Comparison | Both (32) | p | Validation (13) | p | Test (19) | p |
|---|---|---|---|---|---|---|
| Ours Sonnet 5 vs stirrup Opus 5 | 0.583 vs 0.456 | **0.036** | 0.581 vs 0.577 | 0.97 | 0.585 vs 0.374 | **0.003** |
| Ours Sonnet 5 vs stirrup Sonnet 5 | 0.583 vs 0.436 | **0.025** | 0.581 vs 0.403 | 0.058 | 0.585 vs 0.458 | 0.18 |
| Ours adapted Qwen, on vs stirrup Opus 5 | 0.346 vs 0.456 | 0.11 | 0.297 vs 0.577 | **0.005** | 0.380 vs 0.374 | 0.95 |
| Ours adapted Qwen, on vs stirrup Sonnet 5 | 0.346 vs 0.436 | 0.27 | 0.297 vs 0.403 | 0.39 | 0.380 vs 0.458 | 0.48 |
| Ours adapted Qwen, on vs stirrup Qwen, off | 0.346 vs 0.227 | 0.12 | 0.297 vs 0.217 | 0.52 | 0.380 vs 0.234 | 0.16 |
| Ours adapted Qwen, on, Qwen's tags vs stirrup Qwen, off | 0.261 vs 0.227 | 0.64 | 0.238 vs 0.217 | 0.86 | 0.277 vs 0.234 | 0.65 |
| Qwen's tags vs Sonnet's tags (ours adapted Qwen, on) | 0.261 vs 0.346 | 0.053 | 0.238 vs 0.297 | 0.33 | 0.277 vs 0.380 | 0.12 |
| Ours adapted Qwen, on vs off | 0.346 vs 0.261 | 0.072 | 0.297 vs 0.190 | 0.11 | 0.380 vs 0.310 | 0.32 |

## Test split

| Setup | All 19 | Without kind B (12) | Kind B (7) |
|---|---|---|---|
| Stirrup, Opus 5 (1 run) | 0.374 | 0.409 | 0.314 |
| Stirrup, Sonnet 5 (1 run) | 0.458 | 0.520 | 0.351 |
| Ours, Sonnet 5 (2 runs) | **0.585** | **0.680** | 0.422 |
| Stirrup, Qwen 3.5 9B, thinking off (1 run) | 0.234 | 0.258 | 0.193 |
| Stirrup, Qwen 3.5 9B, thinking on (1 run) | 0.157 | 0.164 | 0.147 |
| Ours frozen, Qwen 3.5 9B, thinking off (2 runs) | 0.286 | 0.352 | 0.172 |
| Ours frozen, Qwen 3.5 9B, thinking on (1 run) | 0.145 | 0.202 | 0.046 |
| Ours adapted, Qwen 3.5 9B, thinking off (2 runs) | 0.310 | 0.293 | 0.338 |
| **Ours adapted, Qwen 3.5 9B, thinking on (2 runs)** | **0.380** | **0.418** | 0.315 |
| Ours adapted, Qwen 3.5 9B, thinking on, Qwen's own tags (2 runs) | 0.277 | 0.315 | 0.210 |

Kind B is the 7 scenarios whose answer keys no reading of the question reproduces: 2, 7, 32, 34, 42, 58 and 64.

## Per scenario, test, Qwen 3.5 9B

| Scenario | Kind | Stirrup, off | Stirrup, on | Ours frozen, off | Ours frozen, on | Ours adapted, off | Ours adapted, on | Ours adapted, on, Qwen's tags |
|---|---|---|---|---|---|---|---|---|
| 2 | B | 0.85 | 0.00 | 0.85 | 0.00 | 0.85 | 0.85 | 0.59 |
| 3 |  | 0.78 | 0.68 | 0.97 | 0.65 | 0.32 | 0.77 | 0.67 |
| 7 | B | 0.00 | 0.49 | 0.36 | 0.00 | 0.74 | 0.61 | 0.22 |
| 9 |  | 0.00 | 0.29 | 0.42 | 0.33 | 0.43 | 0.20 | 0.36 |
| 15 |  | 0.00 | 0.00 | 0.45 | 1.00 | 0.00 | 0.00 | 0.05 |
| 16 | A | 0.00 | 0.00 | 0.25 | 0.00 | 0.25 | 0.31 | 0.50 |
| 18 |  | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.80 | 0.08 |
| 24 |  | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 | 0.75 | 0.38 |
| 32 | B | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 34 | B | 0.30 | 0.00 | 0.00 | 0.00 | 0.04 | 0.20 | 0.17 |
| 41 |  | 0.62 | 0.00 | 0.00 | 0.00 | 0.44 | 0.88 | 0.56 |
| 42 | B | 0.20 | 0.00 | 0.00 | 0.00 | 0.72 | 0.50 | 0.50 |
| 43 |  | 0.70 | 0.00 | 0.00 | 0.00 | 0.12 | 0.12 | 0.12 |
| 46 |  | 0.00 | 0.00 | 0.00 | 0.00 | 0.13 | 0.50 | 0.00 |
| 47 |  | 0.00 | 0.00 | 0.71 | 0.38 | 0.52 | 0.38 | 0.85 |
| 52 |  | 1.00 | 1.00 | 1.00 | 0.00 | 0.50 | 0.00 | 0.00 |
| 58 | B | 0.00 | 0.53 | 0.00 | 0.32 | 0.03 | 0.05 | 0.00 |
| 64 | B | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 65 |  | 0.00 | 0.00 | 0.43 | 0.08 | 0.31 | 0.30 | 0.20 |

Our scores are means of the runs listed in the test table. Validation results are reported as aggregates only.

## Qwen's own tags

Qwen 3.5 9B tagged all 1,076 notes once, with thinking off. No answers were used to check or tune the tags.

- **Sonnet's setting failed for Qwen.** Sonnet tags 60 notes per call. With that, Qwen tagged only 799 of 1,076 notes. The parser rejects a note when any part of it is malformed, and Qwen often:
  - wrote relations as objects (`{"head_index": 0, "relation": "hasPart", "tail_index": 4}`) instead of `[head, relation, tail]`;
  - listed an entity as a bare string with no class.
- **Fixes in `harness/tagging.py`:**
  - The parser accepts entities and relations written as objects.
  - A note that fails the strict check keeps its usable part (its valid entities and relations). That part is used if the retry fails or comes back empty.
  - The retry never uses larger batches than the first pass.

  Sonnet never triggered any of these paths: its tags needed no retries.
- **Final settings:** 15 notes per call. With them, 1,020 of 1,076 notes are tagged.
- **Compared with Sonnet's tags** (neither is gold):

  | | Sonnet 5 | Qwen 3.5 9B |
  |---|---|---|
  | Entities per note | 2.82 | 1.97 |
  | Relations per note | 1.73 | 0.78 |
  | Notes with no entity, or untagged | 1 | 215 |

  - **Same text span as Sonnet's entity:** agreement (F1) is 0.44 for objects, 0.56 for activities, 0.53 for states and 0.45 for processes.
  - **Same span and the same object class:** 0.23.
  - **Relations:** 0.09.
- **Effect:** these weaker tags cost our agent about 0.09 (0.346 → 0.261 over the 32 scenarios).

## Training, Qwen with thinking off

| | Training (23) |
|---|---|
| Stirrup, Opus 5 | 0.481 |
| Stirrup, Sonnet 5 | 0.492 |
| Ours, Sonnet 5 (before the tags check) | 0.694 |
| Ours frozen, Qwen 3.5 9B | 0.163 |
| Ours adapted, Qwen 3.5 9B | 0.492 |

- **Training:** most of the frozen agent's failures were the form of the code, not the counting logic. The code had prose or fences mixed in, was wrapped in JSON, was a script without `aggregate()`, returned a bare answer, or used class strings with a wrong prefix that counted nothing. The fixes target exactly these.
- **The fixes did their job on test.** Runs that ended with no answer fell from 22 of 38 (frozen) to 6 of 38 (adapted), both with thinking off.

## How it was run

Our agent used these flags:

`--program label_once --explore-rounds 2 --task-model tokenrouter/qwen/qwen3.5-9b --tag-model anthropic/claude-sonnet-5 --scheme-examples --tag-check --baseline-model claude-opus-5`

- **Adapted:** add `--robust-code`.
- **Thinking off:** `--reasoning off --max-tokens 16000`.
- **Thinking on:** `--max-tokens 32000`.
- **Qwen's own tags:** `--tag-model tokenrouter/qwen/qwen3.5-9b`. The tags were made beforehand with `python -m harness.tagging --scenario 1 --model tokenrouter/qwen/qwen3.5-9b --batch-size 15 --threads 2`, with thinking off.
- **Test:** `evaluation/run_final.py`. Runs:
  - `final_qwen9b_{off,on}_sonnettags` (frozen);
  - `final_qwen9b_{off,on}_robust` and `final_qwen9b_on_robust_p2` (adapted; `_p2` is the second test run);
  - `final_qwen9b_on_robust_qwentags`.
- **Validation:** `harness/run.py --split val`. Runs:
  - `q3_qwen9b_val_{frozen,robust}` (thinking off);
  - `v1_qwen9b_val_on_robust`;
  - `v2_qwen9b_val_on_robust_qwentags`.
- **Stirrup:** `stirrup_qwen9b_{off,on}`. Validation was run with thinking off only, its better test setting.

## Cost

All Qwen calls went through the professor's TokenRouter key. TokenRouter has no usage page, so these are our token counts priced at the rate it reported on sample requests: $0.08 per million input tokens and $0.13 per million output, via the provider Darkbloom. At OpenRouter's list price ($0.161 / $0.237) the totals would be about double.

| | Tokens in / out | Cost |
|---|---|---|
| Our agent, all Qwen runs (training, validation, test, smoke) | 18.0M / 8.6M | $2.56 |
| Stirrup with Qwen (validation, test, smoke) | 54.0M / 0.6M | $4.39 |
| Qwen tagging (three attempts) | 3.5M / 0.5M | $0.35 |
| **Total** | 75.5M / 9.7M | **$7.30** (at most about $14.50 at list price) |

- **Per question:** our agent costs about $0.01 with thinking on and $0.007 with thinking off. Stirrup costs about $0.07–0.09.
- **Why stirrup costs more:** it sends its whole history back every turn, about 0.8–1.2M input tokens per question. Ours uses about 60k.
- **The one-time Sonnet 5 tagging** of the 1,076 notes cost about $3.91 at list price. It was paid earlier on our Claude key and was reused for every run.

## Next steps

1. **Firmer baselines:** stirrup's big-model scores are single runs that swing between splits. More runs would make the big-model comparisons firmer, but each one costs far more than ours.
2. **Better small-model tags:** Qwen's tags cost about 0.09. Options:
   - tag with thinking on, or with fewer notes per call;
   - use a larger open model for the one-time tagging, if it can be hosted.
3. **GEPA:** it gave no gain beyond noise for the big models. It is untested on the Qwen agent, which has more room to improve.
