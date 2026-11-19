# Small-model results: Qwen 3.5 9B, 2026-11-18

Scenario IDs and scores only. We ran our agent and stirrup with Qwen 3.5 9B, a small open model the team could host on a 16–24 GB GPU. Both ran with thinking off and with thinking on. The big-model numbers are from [results-2026-11-15-final-test.md](results-2026-11-15-final-test.md). Nothing was tuned on the test scenarios.

## Summary

- **Best small-model setup:** our agent with the small-model fixes and thinking on scores **0.441** on the 19 test scenarios.
  - That falls between stirrup with Opus 5 (0.374) and stirrup with Sonnet 5 (0.458).
  - Both gaps are within noise (p = 0.52 and 0.88), so it is on par with stirrup on the big models, not better.
- **Same model:** our agent scores above stirrup at every Qwen setting.
  - With thinking on for both: 0.441 against 0.157 (p = 0.03).
  - Each at its best setting: 0.441 against 0.234 (p = 0.085).
- **Thinking on its own made both agents worse.** Stirrup fell from 0.234 to 0.157, and our unchanged agent from 0.286 to 0.145. With the small-model fixes, thinking helped: 0.310 to 0.441.
- **Our agent with Sonnet 5 is still the best overall at 0.585.** It is the only result that is clearly above stirrup on Opus (p = 0.003).
- **Our agent is about 7–13× cheaper per question than stirrup on the same model:** about $0.01 against $0.07–0.09.

**Three caveats:**
- **Sonnet made the tags.** Every Qwen run of our agent answers from the tags Sonnet 5 made once for the 1,076 notes, at about $4, one time. The claim is "Sonnet tags once, then Qwen answers every question". A run where Qwen also does the tagging has not been done yet.
- **The best setup was picked on the test set.** Adapted with thinking on was the best of four Qwen setups on test, and it was never run on validation with thinking on. Treat 0.441 as optimistic until validation confirms it.
- **Few runs.** The thinking-on runs and stirrup have 1 run per scenario. The thinking-off runs of our agent have 2.

## What the setups are

- **Frozen:** the final Sonnet setup exactly, with only the answering model swapped to Qwen 3.5 9B. The setup is scheme examples, guidelines, term report, exact-key check, tags check and 2 explore rounds.
- **Adapted:** frozen plus `--robust-code` (commit 9b429c5). It was developed on training only and accepted on validation. It:
  - recovers runnable code from messy replies;
  - accepts a bare answer;
  - gives one extra attempt;
  - asks again with the exact class strings when nothing was counted;
  - asks for short code.
- **Thinking off:** `--reasoning off` (commit cc8797b) sends `reasoning: {enabled: false}`. `reasoning_effort: none` does not turn thinking off on TokenRouter.
- **Stirrup:** the AssetOpsBench stirrup agent with the same model, run one scenario at a time. Its thinking-off runs used a small local patch to the stirrup runner that sends the same switch when `STIRRUP_REASONING_OFF=1` is set. The patch is not committed to AssetOpsBench.

## Mean closeness on the test split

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
| **Ours adapted, Qwen 3.5 9B, thinking on (1 run)** | **0.441** | **0.522** | 0.302 |

Kind B is the 7 scenarios whose answer keys no reading of the question reproduces: 2, 7, 32, 34, 42, 58 and 64.

## Paired tests

These use per-scenario means over the same 19 scenarios, with an exact two-sided sign-flip test.

| Comparison | Scores | Higher / lower on | p |
|---|---|---|---|
| Ours adapted on vs stirrup Qwen on | 0.441 vs 0.157 | 13 / 3 | **0.029** |
| Ours adapted on vs stirrup Qwen off | 0.441 vs 0.234 | 11 / 3 | 0.085 |
| Ours adapted on vs stirrup Opus 5 | 0.441 vs 0.374 | 9 / 7 | 0.517 |
| Ours adapted on vs stirrup Sonnet 5 | 0.441 vs 0.458 | 8 / 8 | 0.882 |
| Ours adapted on vs ours adapted off | 0.441 vs 0.310 | 9 / 6 | 0.142 |
| Ours frozen off vs stirrup Qwen off | 0.286 vs 0.234 | 7 / 4 | 0.538 |
| Ours adapted off vs stirrup Qwen off | 0.310 vs 0.234 | 9 / 5 | 0.383 |
| Ours frozen on vs ours frozen off | 0.145 vs 0.286 | 2 / 8 | 0.096 |
| Stirrup Qwen on vs stirrup Qwen off | 0.157 vs 0.234 | 4 / 6 | 0.354 |
| Ours Sonnet 5 vs stirrup Opus 5 | 0.585 vs 0.374 | 11 / 4 | **0.003** |
| Ours Sonnet 5 vs stirrup Sonnet 5 | 0.585 vs 0.458 | 10 / 5 | 0.182 |

The final-test doc also pools validation and test for ours on Sonnet 5 against stirrup on Sonnet 5: +0.148, p = 0.006.

## Per scenario, Qwen 3.5 9B

| Scenario | Kind | Stirrup, off | Stirrup, on | Ours frozen, off | Ours frozen, on | Ours adapted, off | Ours adapted, on |
|---|---|---|---|---|---|---|---|
| 2 | B | 0.85 | 0.00 | 0.85 | 0.00 | 0.85 | 0.85 |
| 3 |  | 0.78 | 0.68 | 0.97 | 0.65 | 0.32 | 0.94 |
| 7 | B | 0.00 | 0.49 | 0.36 | 0.00 | 0.74 | 0.62 |
| 9 |  | 0.00 | 0.29 | 0.42 | 0.33 | 0.43 | 0.40 |
| 15 |  | 0.00 | 0.00 | 0.45 | 1.00 | 0.00 | 0.00 |
| 16 | A | 0.00 | 0.00 | 0.25 | 0.00 | 0.25 | 0.62 |
| 18 |  | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.80 |
| 24 |  | 0.00 | 0.00 | 0.00 | 0.00 | 0.50 | 1.00 |
| 32 | B | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 34 | B | 0.30 | 0.00 | 0.00 | 0.00 | 0.04 | 0.04 |
| 41 |  | 0.62 | 0.00 | 0.00 | 0.00 | 0.44 | 0.88 |
| 42 | B | 0.20 | 0.00 | 0.00 | 0.00 | 0.72 | 0.50 |
| 43 |  | 0.70 | 0.00 | 0.00 | 0.00 | 0.12 | 0.25 |
| 46 |  | 0.00 | 0.00 | 0.00 | 0.00 | 0.13 | 1.00 |
| 47 |  | 0.00 | 0.00 | 0.71 | 0.38 | 0.52 | 0.38 |
| 52 |  | 1.00 | 1.00 | 1.00 | 0.00 | 0.50 | 0.00 |
| 58 | B | 0.00 | 0.53 | 0.00 | 0.32 | 0.03 | 0.10 |
| 64 | B | 0.00 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 |
| 65 |  | 0.00 | 0.00 | 0.43 | 0.08 | 0.31 | 0.00 |

Our thinking-off scores are means of 2 runs. The big-model per-scenario scores are in the final-test doc.

## Training and validation, Qwen with thinking off

| | Training (23) | Validation (13) |
|---|---|---|
| Stirrup, Opus 5 | 0.481 | 0.577 |
| Stirrup, Sonnet 5 | 0.492 | 0.403 |
| Ours, Sonnet 5 | 0.694 (before the tags check) | 0.581 (before the tags check) |
| Ours frozen, Qwen 3.5 9B | 0.163 | 0.016 |
| Ours adapted, Qwen 3.5 9B | 0.492 | 0.190 |

- **Training:** most of the frozen agent's failures were the form of the code, not the counting logic. The code had prose or fences mixed in, was wrapped in JSON, was a script without `aggregate()`, returned a bare answer, or used class strings with a wrong prefix that counted nothing. The fixes target exactly these.
- **The fixes did their job on test.** Runs that ended with no answer fell from 22 of 38 (frozen) to 6 of 38 (adapted), both with thinking off.

## How it was run

Our agent was run with `evaluation/run_final.py` using these flags:

`--program label_once --explore-rounds 2 --task-model tokenrouter/qwen/qwen3.5-9b --tag-model anthropic/claude-sonnet-5 --scheme-examples --tag-check --baseline-model claude-opus-5 --threads 1`

- **Adapted:** add `--robust-code`.
- **Thinking off:** `--reasoning off --repeats 2 --max-tokens 16000`.
- **Thinking on:** `--repeats 1 --max-tokens 32000`.
- **Runs:** `final_qwen9b_{off,on}_sonnettags` (frozen) and `final_qwen9b_{off,on}_robust` (adapted).
- **Stirrup runs:** `stirrup_qwen9b_{off,on}`.
- **Rate limit:** TokenRouter allows about 15 requests a minute, so our agent ran on one thread. Stirrup ran one scenario at a time because each scenario resets the shared CouchDB.

## Cost

All Qwen calls went through the professor's TokenRouter key. TokenRouter has no usage page, so these are our token counts priced at the rate it reported on sample requests: $0.08 per million input tokens and $0.13 per million output, via the provider Darkbloom. At OpenRouter's list price ($0.161 / $0.237) the totals would be about double.

| | Tokens in / out | Cost |
|---|---|---|
| Our agent, all Qwen runs (training, validation, test, smoke) | 11.0M / 4.0M | $1.40 |
| Stirrup with Qwen (test, smoke) | 39.3M / 0.4M | $3.20 |
| **Total** | 50.3M / 4.4M | **$4.60** (at most about $9.10 at list price) |

- **Per test question:** our agent costs about $0.007 with thinking off and $0.010 with thinking on. Stirrup costs about $0.09 and $0.07. Stirrup sends its whole history back every turn, about 0.8–1.2M input tokens per question, against about 60k for ours.
- **The one-time Sonnet 5 tagging** of the 1,076 notes cost about $3.91 at list price. It was paid earlier on our Claude key and was reused for every run.

## Next steps

1. **Qwen-only tags:** Qwen tags the notes itself (about 18 calls, about $0.10), then the best setup runs on test. This gives a number with no big model anywhere.
2. **Validate the best setup:** run adapted with thinking on over the 13 validation scenarios, because it was picked on test.
3. **More runs:** a second test run of the best setup, and pooling validation with test as we did for Sonnet, so the small-model comparisons can reach significance.
