# Final serving study (30 November 2026)

This is the final, repeated measurement of the self-hosted Qwen 3.5 9B server on one NVIDIA L4.
It follows the pilot in [RESULTS.md](RESULTS.md), which showed that single runs cannot separate serving settings.
The tables are produced by `uv run python -m profiling.final_summary --csv serving/final-metrics.csv`; one row per run is in [final-metrics.csv](final-metrics.csv) and in the W&B group `serving-final`.

## Result in short

- **Serving speed on fixed work:** the optimized server (FP8 weights, prefix cache, speculative decoding with two draft tokens) is 6.0 times faster than the unoptimized server at four concurrent requests and 7.5 times faster at eight.
- **End to end:** the same 10 questions take 850 s on the optimized server against 6,536 s on the unoptimized one, 7.7 times faster (single runs: 6.7 to 9.8 times). Cost per question falls from $0.086 to $0.011 at the Spot rate.
- **Answer quality:** mean closeness is 0.641 optimized against 0.653 unoptimized (paired sign-flip p = 0.93). No arm differs from another beyond run-to-run noise. A separate team study on a different cohort did measure a drop with FP8 (see below), so this holds for these ten questions only.
- **Repetition stop:** stopping looping replies early brought the mean down to 638 s (10.3 times faster than the baseline), but the ranges overlap with the runs without it, so three repeats do not settle the gain.
- **Eight clients** did not help on a 10-question batch end to end, although they do on fixed work.

## Setup

| Item | Value |
|---|---|
| Hardware | GCP `g2-standard-8` in us-east4: one NVIDIA L4 (24 GB), 8 vCPU, 32 GB RAM |
| Software | vLLM 0.22.0, PyTorch 2.11.0 with CUDA 12.9, Qwen 3.5 9B at the pinned revision in `serving/vm/benchmark.env` |
| Server | 65,536-token context, CUDA Graphs on, default scheduler budget; a fresh server (empty prefix cache) for every run |
| Harness | label-once, thinking off, temperature 0, at most 8,000 output tokens per call |
| Questions | 10 training questions: 8, 21, 22, 23, 26, 28, 37, 38, 40, 50 (a seeded draw from the 23 usable training questions, excluding the pilot's eight) |
| Inputs | the same Claude Sonnet 5 tags and worked examples for every run, fingerprinted by `serving_bench` |
| Client | a laptop, through an IAP tunnel and an OpenSSH port forward |

Closeness is the benchmark score: for each number in an answer, the smaller of predicted and key value divided by the larger, averaged.
TPOT is the server's mean time per output token.

## Fixed-length replay: serving speed only

Each row sends the first real request of each of the 10 questions and forces exactly 512 output tokens, so every row generates the same 5,120 tokens.
One run per row.

| Configuration | Clients | Batch, s | Output tokens/s | TPOT, ms | Speedup |
|---|---|---|---|---|---|
| BF16 (unoptimized) | 1 | 373.3 | 13.7 | 64.5 | 1.00x |
| BF16 | 4 | 149.6 | 34.2 | 88.3 | 2.49x |
| + prefix cache | 4 | 131.0 | 39.1 | 77.5 | 2.85x |
| + FP8 weights | 4 | 86.7 | 59.1 | 50.7 | 4.31x |
| + MTP, 2 draft tokens | 4 | 62.0 | 82.6 | 35.5 | 6.02x |
| + MTP, 2 draft tokens | 8 | 49.5 | 103.4 | 44.8 | 7.54x |

The prefix cache hit on 50.5% of prompt tokens, and 78% of MTP draft tokens were accepted.

## Full harness: end-to-end time and quality

Five arms on the same 10 questions. Arms B to E ran three times each, and A ran once.
Values are means with the range over runs in brackets.

| Arm | Runs | Batch time, s | Questions/min | Speedup vs A | Output tokens | Abandoned tokens | TPOT, ms | Closeness | Exact | USD/question (Spot) |
|---|---|---|---|---|---|---|---|---|---|---|
| A: BF16, no prefix cache, 1 client | 1 | 6,536 | 0.09 | 1.00x | n/a | n/a | 65.1 | 0.653 | 1/10 | 0.0861 |
| B: FP8 + prefix + MTP2, 4 clients | 3 | 850 (664 to 979) | 0.73 (0.61 to 0.90) | 7.69x (6.67 to 9.84) | 69,960 (54,297 to 85,688) | 0 (0 to 0) | 33.6 (33.4 to 34.1) | 0.641 (0.631 to 0.652) | 1/10, 1/10, 1/10 | 0.0112 (0.0087 to 0.0129) |
| C: BF16 + prefix, 4 clients | 3 | 2,872 (2,635 to 2,997) | 0.20 (0.20 to 0.20) | 2.28x (2.18 to 2.48) | 65,791 (61,919 to 68,061) | 37,124 (29,258 to 44,464) | 77.5 (77.1 to 78.0) | 0.635 (0.577 to 0.712) | 1/10, 1/10, 0/10 | 0.0391 (0.0386 to 0.0395) |
| D: B + repetition stop, 4 clients | 3 | 638 (511 to 845) | 0.99 (0.71 to 1.17) | 10.25x (7.73 to 12.78) | 56,567 (48,683 to 69,973) | 0 (0 to 0) | 34.4 (33.8 to 35.1) | 0.612 (0.584 to 0.664) | 2/10, 1/10, 0/10 | 0.0084 (0.0067 to 0.0111) |
| E: B + repetition stop, 8 clients | 3 | 793 (519 to 1,075) | 0.79 (0.56 to 1.04) | 8.24x (6.08 to 12.58) | 67,703 (59,420 to 80,369) | 0 (0 to 0) | 40.3 (39.5 to 41.7) | 0.586 (0.574 to 0.610) | 2/10, 0/10, 1/10 | 0.0107 (0.0076 to 0.0142) |

Paired comparisons average each question over an arm's runs, then test the 10 per-question differences with a two-sided sign-flip test.

| Comparison | Speedup (mean batch time) | Closeness difference | Sign-flip p |
|---|---|---|---|
| B against A | 7.69x | -0.012 | 0.93 |
| B against C | 3.38x | +0.007 | 0.90 |
| C against A | 2.28x | -0.018 | 0.87 |
| D against B | 1.33x | -0.030 | 0.49 |
| E against D | 0.80x | -0.025 | 0.72 |
| D against A | 10.25x | -0.041 | 0.74 |
| E against A | 8.24x | -0.067 | 0.53 |

For reference, the hosted API with thinking on scored 0.703 on the same 10 questions (ladder run t5, one run).

## What the measurements show

**The optimizations hold end to end.** B is 7.7 times faster than A, and its slowest run (979 s) is still 6.7 times faster. Per-token time on the server was stable across runs (33.4 to 34.1 ms), so the spread in batch time comes from how many tokens the model generated (54k to 86k on identical inputs), not from the server.

**FP8 and MTP do not change answer quality on this cohort, but a second study disagrees.** B and C differ only in FP8 weights and MTP. Their closeness differs by 0.007 (p = 0.90), far less than the spread between C's own three runs (0.577 to 0.712). A separate three-pair study by the team on a different ten-question training cohort (IDs 17, 26, 20, 11, 28, 59, 37, 49, 30, 22; MTP off; 32,000-token cap) measured mean closeness 0.625 for BF16 and 0.474 for FP8, a drop of 0.15 in every pair ([precision follow-up](https://github.com/HPML-Team-36-AssetOpsBench-Harness/HPML-project-36/blob/1209a55424c215a6b096d27227502d60f8e9a980/serving/RESULTS.md#ten-question-bf16-versus-fp8-follow-up)). The two cohorts share four questions. Whether FP8 costs accuracy is therefore not settled: it did not on these ten questions and did on those ten.

**A slow server loses work to the client timeout.** In arm C the server generated 37,124 more tokens per run than the harness received (36% of everything it generated). These belong to requests the client abandoned. A looping reply runs to the 8,000-token cap, which takes over 10 minutes at C's 78 ms per token, and the client library gives up after 10 minutes and sends the request again. The optimized server finishes the same call in about 4.5 minutes, and arms B, D and E abandoned nothing. This is why C is 3.4 times slower than B end to end but only 2.1 times slower on the replay. We confirmed on the live server that an abandoned request adds to the token counters without being counted as a finished request.

**The repetition stop reduces runaway replies but does not remove them.** Greedy decoding with thinking off sometimes loops. In arm B, 9 calls over three runs hit the 8,000-token cap. With vLLM's repetition detection (stop when a pattern of 8 to 512 tokens repeats 6 times) arm D had 2 such calls, and its mean batch time was 638 s against 850 s. The ranges overlap (511 to 845 s against 664 to 979 s) and closeness was 0.612 against 0.641 (p = 0.49), so the gain is plausible but not established by three runs. Some long replies are not exact repeats and still reach the cap. A stopped reply can also trigger a retry: in the last E run the server stopped 11 of 38 calls for repetition, and one question took 9 calls.

**Eight clients do not shorten a 10-question batch.** E was not faster than D (793 s against 638 s). With 10 questions, a batch ends when its slowest question ends, and that question's calls run one after another at any client count, each a little slower at eight clients (40 ms per token against 34 ms). Eight clients pay off when there is more queued work than slots, as in the replay.

## Caveats

- **A ran once, in two parts.** A Spot preemption stopped the first attempt after 7 questions. Their scores were rebuilt from the saved answers, the other 3 questions ran after the restart, and the batch time is the sum of the 10 question times (one client runs them one after another). A's token counts and server metrics cover the last 3 questions only.
- **Spot, then on-demand.** After the preemption the same VM was switched to on-demand pricing, so arms B to E and the second part of A ran on demand. The hardware is identical. Costs above use the us-east4 Spot rate of $0.474 per hour for comparison with the pilot; the on-demand list price is about $0.85 per hour, 1.8 times higher.
- **8,000-token cap.** The pilot allowed 32,000 output tokens per call. One looping call in the first baseline attempt ran past 15,000 tokens (16 minutes at the baseline's speed, and 35 minutes if it reached the cap), so all final runs use 8,000. Typical calls produce about 1,200 tokens.
- **Different code for D and E.** The repetition stop is a change in `common/lm.py`, so D and E have a different harness fingerprint from A, B and C by design. It is off unless `VLLM_REPETITION_STOP` is set.
- **Two answers failed.** One question in C run 2 and one in E run 1 ended with an aggregation error. They score 0 in closeness, and cost per question counts completed questions only.
- **Small cohort.** Ten training questions and three repeats bound the noise but do not remove it. Validation and test questions were not used.
- **Tunnel.** `gcloud compute ssh` on Windows uses PuTTY, whose port forward stalled when two or more large requests ran at once (4 of 8 parallel requests failed through it, 0 of 8 on the VM itself). All results here went through an IAP tunnel with OpenSSH; replays measured through PuTTY were discarded.

## Reproduce

Commands are in the main [README](../README.md#6-how-to-reproduce). See the [VM setup script](vm/setup.sh).
