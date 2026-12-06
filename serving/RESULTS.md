# AssetOpsBench serving experiments

These runs evaluate vLLM serving changes on the existing label-once harness from main.
The deployment builds on PR #11. The original benchmark data, model replies, generated
counting code, profiler traces, and billing records remain in the private run store.

## Primary frozen L4 sign-off

The signed-off configuration is **R0 + A3 + A5 at C4/S4**, frozen at
`40f45ad` with 32K BF16, MTP off, and prefix caching off. Its two Wave 2C
Val-13 repeats averaged **0.60152 Closeness**. Including A1/A2 from Wave 3C,
the four same-configuration Val repeats averaged **0.58928**.

The single-shot **19-question Test scored 0.54722 Closeness**, including
**0.60729** on the 12 non-kind-B questions. The all-19 run took **35.41 active
minutes**, finished **19/19 error-free**, and cost an estimated **$0.02652 per
question** in active compute. [Test execution record](experiments/TEST_SIGNOFF.md)

## Post-sign-off Wave 3 systems deep-dive

Wave 3 used Train and Val only. The four-path Gated DeltaNet probe measured
maximum absolute logit shifts of **0.544–0.750** during MTP verification
versus **0.219** in the MTP-off mixed-prefill and preemption comparisons.
In the instrumented Train run, the DSPy writer's `reasoning` field accounted
for **74.8%** of writer output tokens. [Wave 3B measurements](experiments/WAVE3B.md)

The opt-in `--a6-concise-writer` extends the Val-13 speed–quality trade-off.
Each row averages two repeats. The A5 controls come from Wave 3C and the
A5+A6 arms from Wave 3D. Wave 3D ran its two A6 arms in one same-VM ABBA.

| Concurrency | Writer | Output tokens | Active min | Closeness | Speedup vs R0 |
| --- | --- | ---: | ---: | ---: | ---: |
| C4/S4 | A5 | 62,338.0 | 26.74 | 0.57703 | — |
| C4/S4 | A5+A6 | 39,404.5 | **17.68** | **0.55299** | **5.86×** |
| C6/S6 | A5 | 59,391.5 | 21.30 | 0.51045 | — |
| C6/S6 | A5+A6 | 38,921.5 | **13.87** | **0.50627** | **7.47×** |

Speedups use the historical R0 Val-13 batch at 103.62 active minutes. R0
resumed after an interruption, so these ratios are descriptive. The A5 and
A5+A6 rows also span different VMs and transport revisions. The Wave 3C B1
aggregation error remains in its task score, consistent with the Wave 3D
rule. [Wave 3C repeats](experiments/WAVE3C.md) · [Wave 3D matrix](experiments/WAVE3D.md)

<!-- phase3-ledger:start -->

## Track 1 · System replay scaling

All rows use the same four frozen Train requests and 512 output tokens per request. Phase 1B tests graph capture, concurrency, context and draft width. Phase 2B tests the smaller sequence ceiling, compile-cache state, concurrency and precision.

| Replay | C | Context | Max seqs | Graphs | Drafts | Startup KV | Preempts | Queue p95 s | TTFT p95 ms | TPOT p95 ms | Accepted/round | Out tok/s | USD/1K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| phase1b · base-c1-nograph | 1 | 65,536 | 16 | off | 0 | 130,048 | 0 | 0.28 | 7000 | 73.75 | — | 13.61 | 0.0104 |
| phase1b · base-c1-graph | 1 | 65,536 | 16 | default | 0 | 126,464 | 0 | 0.28 | 4875 | 73.75 | — | 13.85 | 0.0102 |
| phase1b · base-c4-65k | 4 | 65,536 | 16 | default | 0 | 126,464 | 0 | 14.00 | 19000 | 98.33 | — | 38.21 | 0.0037 |
| phase1b · base-c4-32k | 4 | 32,768 | 16 | default | 0 | 70,500 | 0 | 14.00 | 19333 | 98.75 | — | 35.27 | 0.0040 |
| phase1b · mtp1-c4-32k | 4 | 32,768 | 16 | default | 1 | 45,590 | 0 | 38.00 | 72000 | 73.33 | 0.90 | 30.76 | 0.0046 |
| phase1b · mtp2-c4-32k | 4 | 32,768 | 16 | default | 2 | 42,598 | 0 | 38.00 | 72000 | 72.50 | 1.54 | 33.01 | 0.0043 |
| phase2b · base-c4-s16 | 4 | 32,768 | 16 | default | 0 | 70,500 | 0 | 14.00 | 19000 | 98.75 | — | 35.80 | 0.0040 |
| phase2b · mtp2-c4-s4 | 4 | 32,768 | 4 | default | 2 | 44,470 | 1 | 38.00 | 72000 | 73.33 | 1.60 | 31.43 | 0.0045 |
| phase2b · mtp2-c3-s4 | 3 | 32,768 | 4 | default | 2 | 88,473 | 0 | 9.00 | 19000 | 72.50 | 1.55 | 37.97 | 0.0037 |
| phase2b · mtp2-c2-s4 | 2 | 32,768 | 4 | default | 2 | 88,473 | 0 | 2.40 | 9500 | 70.00 | 1.63 | 37.23 | 0.0038 |
| phase2b · mtp2-c4-s4-warm | 4 | 32,768 | 4 | default | 2 | 88,473 | 0 | 14.00 | 19000 | 72.50 | 1.68 | 54.22 | 0.0026 |
| phase2b · fp8-mtp2-c4-s4 | 4 | 32,768 | 4 | default | 2 | 165,712 | 0 | 14.00 | 19333 | 48.75 | 1.62 | 54.62 | 0.0026 |

The same BF16 MTP C4/S4 command reported **44.5K → 88.5K startup KV tokens (1.99×)** from cold to warm compile cache. Warm MTP reached **54.22 output tok/s**, +51.5% over fresh BF16 base and 99.3% of selective FP8. Base and warm MTP each reached four running with no waiting before any replay request finished. Both had zero KV preemptions in replay. The Val matrix used BF16 throughout.

## Track 2 · Train ablation and paired Val waterfall

### 32-question Train ablation

| Arm | N | Closeness | W/T/L vs R0 | Exact | Calls/Q | Client out | Max context |
| --- | --- | --- | --- | --- | --- | --- | --- |
| transport-fixed-r0 | 32 | 0.38733 | 0/32/0 | 1/32 | 3.59 | 337,436 | 52,878 |
| r0-a3 | 32 | 0.53431 | 15/15/2 | 2/32 | 3.62 | 203,602 | 32,256 |
| r0-a3-a1 | 32 | 0.43714 | 16/7/9 | 1/32 | 4.09 | 350,780 | 32,256 |

Train isolated A3 and A1 on the 65,536-context BF16 base. A3 improved mean Closeness and reduced client output. A1 skipped no second rounds and lowered mean Closeness when added to A3.

### 13-question Val quality

All arms use four clients and keep prefix caching disabled. R0 and R0 + A3 use the BF16 base at 65,536 context. Full co-design adds two BF16 MTP drafts, the warm compile cache and a 32,768-token limit.

All-13 Closeness and exact include terminal scored errors. The shared no-error subset is the intersection across all three arms. W/T/L compares each row with R0 using a tie tolerance of 1e-12.

| Arm | N | Closeness | Shared no-error N | Shared Closeness | Δ vs R0 | Δ vs A3 | W/T/L vs R0 | Exact | No error | Scored errors | Client timeouts | Scored connection errors | Context rejects across attempts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R0 | 13 | 0.50608 | 10 | 0.53648 | +0.00000 | — | 0/13/0 | 0/13 | 12 | aggregation 1 | 0 | 0 | 2 |
| R0 + A3 | 13 | 0.51633 | 10 | 0.65188 | +0.01025 | — | 5/4/4 | 0/13 | 11 | aggregation 2 | 0 | 0 | 0 |
| Full co-design | 13 | 0.48026 | 10 | 0.50499 | -0.02582 | -0.03607 | 4/3/6 | 1/13 | 12 | aggregation 1 | 0 | 0 | 0 |

### Val serving and cost

| Arm | Calls/Q | Client out | Engine out | Contexts observed | Max context | Finishes | Startup KV min | Startup KV max | Preempts | Accepted/round |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R0 | 3.23 | 86,182 | 150,182 | 42 | 52,472 | length 1, stop 41 | 72,704 | 124,416 | 5 | — |
| R0 + A3 | 3.00 | 78,151 | 78,151 | 39 | 32,256 | length 3, stop 36 | 126,464 | 126,464 | 0 | — |
| Full co-design | 3.15 | 83,774 | 83,774 | 41 | 32,256 | length 3, stop 38 | 88,473 | 88,473 | 2 | 1.76 |

| Arm | Resumed | Active s | Actual-tier USD/Q est. | Same-region g2-standard-8 Spot USD/Q est. |
| --- | --- | --- | --- | --- |
| R0 | True | 6,217.3 | 0.07352 | 0.07352 |
| R0 + A3 | False | 2,017.0 | 0.02602 | 0.02602 |
| Full co-design | False | 1,267.9 | 0.01499 | 0.01499 |

A3 changed mean Closeness by +0.01025 against R0. The warm serving bundle changed it by -0.03607 against R0 + A3. These paired observations cover one batch per arm. The largest observed full co-design response context was 32,256 tokens, leaving 512 tokens under the server limit. Context was measured for 41 of 41 scored-attempt calls. The base arms used the same launch command with different measured startup KV capacity. When an arm resumed, treat runtime comparisons as descriptive. Full co-design changed active wall time by -37.1% versus R0 + A3. The Val setup repeated the startup change from 44,470 to 88,473 KV tokens.

Client tokens cover the latest scored attempt. Engine tokens include abandoned and retried work when all working sessions have a validated counter. Cost estimates apply the published VM rate to measured active time per no-error completed question. Startup, disk, network, credits and invoiced charges are outside these estimates. A dash marks an unavailable or inapplicable value.

[Google Cloud G2 rates](https://cloud.google.com/products/compute/pricing/accelerator-optimized)· [Experiment ledger](experiments/LEDGER.csv)

<!-- phase3-ledger:end -->

<!-- wave2-ledger:start -->

## Wave 2B · 32K BF16 serving

- Track 1A reached **59.68 output tok/s** at k=3 on the four-request C4/S4 repeat.
- Track 1B reached **57.50 output tok/s** at MTP off and C8/S8 on the eight-request replay, with eight running requests and zero KV preemptions.
- On Val-13 at C4/S4, the mean paired Closeness change for k=2 minus MTP off was **-0.09485**. Both pairs favored MTP off. [Wave 2B results](experiments/WAVE2B.md)

## Wave 2C · A5 and BF16 concurrency

On Train-32 at C4/S4, adding A5 to R0 + A3 changed paired Closeness by **+0.061** and reduced client output tokens by **33.6%**.

| Val batch | Closeness | Exact | KV preemptions | Peak running | Client out | Engine out | Length finishes | A5 compactions | Active min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C4_1 | 0.61266 | 1/13 | 0 | 4 | 67,421 | 67,421 | 7 | 4 | 32.35 |
| C8_1 | 0.50815 | 0/13 | 1 | 8 | 66,644 | 66,644 | 7 | 5 | 18.75 |
| C8_2 | 0.52698 | 1/13 | 3 | 8 | 64,577 | 64,577 | 2 | 2 | 21.46 |
| C4_2 | 0.59038 | 0/13 | 0 | 4 | 67,302 | 67,302 | 5 | 2 | 26.19 |

Across two repeats, **C4/S4 scored 0.60152 in 29.27 active min**, and **C8/S8 scored 0.51757 in 20.11 active min**.
Both C8/S8 batches reached eight running requests and recorded KV preemptions. The -0.08395 Closeness difference coincided with those preemptions. This comparison cannot establish their contribution to the score difference.
Client and engine output totals agreed in all four batches.

**Test sign-off configuration** is R0 + A3 + A5 at 32K BF16, MTP and prefix caching off, C4/S4. C8/S8 is the faster measured Pareto point. [Wave 2C results](experiments/WAVE2C.md) · [Experiment ledger](experiments/LEDGER.csv)

## Single-L4 Test sign-off

One frozen C4/S4 run on a Standard `g2-standard-8` in `us-central1-a` used a warm compile cache with 124,121 startup KV tokens. Pre-Test revision `40f45ad2b0224418c7844a78dda44986a727a355`. [Test execution record](experiments/TEST_SIGNOFF.md)

| Test cohort | Closeness | Exact | No error | Active min | Est. active compute USD per error-free question |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 19 | 0.54722 | 2/19 | 19/19 | 35.41 | $0.02652 |

Client / engine output tokens were **83,785 / 83,785**. Client finish reasons were length 8, stop 51. A5 compactions by trigger were truncated 8. vLLM recorded **0 KV preemptions**.

<!-- wave2-ledger:end -->

### Historical Test comparisons

The all-19 result is primary. The 12 non-kind-B questions were the
previously reported subset. These runs use different deployments and
run protocols, so the score differences are descriptive.
[Historical scores and cohort definition](../docs/results-overview.md)

| Setup | All-19 Closeness | Non-kind-B Closeness (12) |
| --- | ---: | ---: |
| Single L4 R0 + A3 + A5 | 0.54722 | 0.60729 |
| Historical hosted Qwen 9B harness | 0.433 | 0.533 |
| Historical Stirrup Qwen 9B | 0.234 | — |

The active compute estimate uses the Standard regional VM rate and
active batch wall-clock. Setup, disk, networking and credits are outside
the estimate. Billed charges were unavailable.
[Google Cloud G2 pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized)

## What the measurements support

The full-harness runs show substantial run-to-run variation. The same
FP8 + prefix + one-draft MTP preset on the same eight pilot questions at four
clients took 698.01, 930.01 and 721.87 s. Closeness was 0.4779, 0.5764 and
0.4246 respectively. Use the fixed-output replays for serving speed claims.
Treat the full-harness timings, per-question costs and scores as observations
from the recorded batches. See [Alex's review](https://github.com/HPML-Team-36-AssetOpsBench-Harness/HPML-project-36/pull/12#issuecomment-7246644034).

### Fixed-length replay results

The replays used the same eight first requests, four clients and 512 output
tokens per request. Both sides of each pair generated 4,096 tokens.

| Change | Pairs | Observed replay result |
|---|---:|---|
| MTP one to two drafts | 3 | Mean TPOT fell 12.2–14.2% in all three pairs. Batch time tied once and fell 8.8% and 8.9% in the other pairs. |
| Scheduler budget 2,048 to 4,096 | 1 | Batch time rose from 48.03 to 56.39 s in this pair. |
| CUDA Graphs default to off | 1 | Batch time rose from 47.96 to 58.70 s and mean TPOT rose from 38.36 to 39.77 ms in this pair. |

### Full-harness observations

- In the pilot MTP pair, batch time was 721.87 versus 331.51 s, estimated
  compute cost was $0.01188 versus $0.00546 per question, and Closeness was
  0.4246 versus 0.4933. The two-draft run generated 36.4% fewer tokens.
- In the BF16 validation pair with prefix caching disabled versus cold,
  batch time was 1,311.7 versus 3,670.4 s. The engine counted 50,876 versus
  157,382 output tokens. The 2.80× ratio describes those two batches.
- In the BF16 versus FP8 prefix pilot pair, Closeness was 0.5071 versus
  0.3794. Repeated paired runs are needed to estimate a precision effect.

The eight training questions were a pilot set. It includes 54 and 61, which
Alex identified as partial-credit kind B cases. The serving runs used
thinking off and temperature 0. The published 0.428 is a historical
held-out aggregate from the thinking-on setup.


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
At the published standard input and output token rates, the API metering implies
$0.0610 for the batch ($0.00763/question) before any cache pricing. Reported usage
included 235,776 cached input tokens. Provider receipts are needed for the actual
amount. [TokenRouter model pricing](https://www.tokenrouter.com/models/qwen/qwen3.5-9b/)

## BF16 prefix cache at one client

A fresh vLLM process started the cold batch with an empty prefix cache. Requests
could reuse prefixes produced by preceding requests in the same batch. The warm
batch followed immediately on that process. All three runs had matching input
fingerprints and scored all eight questions without harness errors.

| Configuration | Batch s | Question p50 / p90 (s) | Questions/min | Output tok/s | Spot compute USD/q | Closeness | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16, prefix disabled | 2,437.0 | 242.0 / 486.6 | 0.1970 | 14.20 | 0.0401 | 0.5694 | 1/8 |
| BF16 prefix cold | 2,788.8 | 224.8 / 578.3 | 0.1721 | 14.84 | 0.0459 | 0.4255 | 1/8 |
| BF16 prefix warm | 2,785.9 | 224.7 / 578.4 | 0.1723 | 14.86 | 0.0459 | 0.4255 | 1/8 |

| Configuration | TTFT p50 / p90 (s) | Mean TPOT (ms) | Mean queue (µs) | GPU peak (MiB) | Prefix hit rate |
|---|---:|---:|---:|---:|---:|
| BF16, prefix disabled | 5.26 / 7.05 | 65.0 | 18.6 | 20,412 | — |
| BF16 prefix cold | 1.66 / 6.04 | 65.0 | 19.0 | 20,342 | 59.0% |
| BF16 prefix warm | 1.66 / 5.75 | 65.1 | 19.8 | 20,342 | 59.0% |

In these pilot batches, median TTFT was 68.5% lower with prefix caching,
and mean prefill was 5.23 s with caching disabled, 2.36 s cold and 2.28 s
warm. The cold and warm groups produced the same answers and
output-token counts on all eight questions. Warming saved 2.9 s (0.10%) over the
cold batch. Relative to BF16 with caching disabled, both prefix runs generated
19.6% more tokens, kept nearly the same TPOT, and took about 14% longer overall.
One question generated 8,215 extra tokens and took 520 s longer in the cold
comparison. Mean Closeness was 0.1439 lower, with four lower scores and four
ties. These single batches measure performance and quality on the frozen
workload. More repeats are needed to estimate the variability of the disabled
versus enabled comparison.

The compute column uses batch duration at the Northern Virginia G2 Spot list
rate of $0.474072/hour. Disk charges, startup, and credits require separate
accounting. Actual billed USD per batch is pending. The [full training metrics
CSV](train-metrics.csv) has token counts, timing, memory and the paired score
differences. vLLM timing percentiles interpolate histogram buckets. Mean queue
time comes from the histogram sum and count and is more informative here.
[Google Cloud G2 rates](https://cloud.google.com/products/compute/pricing/accelerator-optimized)

## Decode profiling

The unprofiled BF16 control spent 66.19 s decoding versus 5.23 s in prefill on
the mean request. Decode accounted for 92.7% of the prefill-plus-decode time.
The cold and warm BF16 prefix batches spent 97.0% and 97.1% of that time in
decode. These ratios use complete batches and server request means.

A separate cold prefix diagnostic on train 51 recorded 128 vLLM worker steps
with the Torch CUDA profiler. It captured 119 decode and nine context steps.
The diagnostic client stopped after the trace was saved. Its runtime and score
are excluded from the comparisons. GPU annotations covered 8.10 s of decode and
6.47 s of context in this early slice. The trace contained 67,960 kernel launches. BF16 matrix-vector kernels
accounted for 7.39 s of the 11.56 s summed CUDA kernel durations. The sum can
include overlap. The capture covers an early slice and the full-batch request
metrics determine the decode bottleneck. Device bandwidth counters would be
needed to confirm a bandwidth limit.

## Cold BF16 prefix concurrency

The same BF16 prefix preset and frozen training workload started from empty
caches at all three client counts.

| Clients | Batch s | Question p50 / p90 (s) | Questions/min | Server output tok/s | Spot compute USD/q | Closeness | Exact |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,788.8 | 224.8 / 578.3 | 0.1721 | 14.84 | 0.0459 | 0.4255 | 1/8 |
| 2 | 2,660.7 | 313.9 / 1,022.1 | 0.1804 | 21.02 | 0.0438 | 0.5155 | 1/8 |
| 4 | 945.3 | 319.6 / 641.0 | 0.5078 | 40.55 | 0.0156 | 0.5071 | 1/8 |

Two clients raised server token throughput by 41.6% and completed questions
per minute by 4.8%. Mean TPOT rose from 65.0 to 70.8 ms and p90 question latency
rose by 76.7%. Sampled GPU memory reached 22,196 MiB, with zero preemptions.
At one client both token meters counted 41,394 output tokens. At two clients
vLLM counted 55,915 and the harness usage counted 47,660 across 33 requests.
Both totals increased and the difference remains unresolved. The CSV reports
client and server token throughput separately. Both meters agreed on 38,332
output tokens at four clients.

In the recorded batches, four clients completed 2.95× as many questions per
minute as one cold prefix client, with 66.1% lower estimated compute cost per
question. Server token throughput was 2.73× higher and the workload generated
7.4% fewer tokens.
Mean TPOT increased to 80.1 ms, p50 TTFT to 3.08 s, and mean request queue time
to 0.427 s. The sampled GPU peak was 22,360 MiB with zero preemptions. Question
p90 rose 10.8% compared with one client. The full CSV includes both cache
hit rates and tail timing.

All cold prefix settings fell below the train Closeness screen of 0.03 below
the BF16 base. Four clients had the highest observed throughput and were
fixed for the decode ablations. Validation remains a separate paired check.

## Decode ablations at four clients

All batches below use the eight frozen questions, an empty initial cache and
the four-client workload. The FP8 arm applies online quantization to the same
model checkpoint.

| Preset | Batch s | Question p50 / p90 (s) | Mean TPOT (ms) | Questions/min | Spot compute USD/q | Closeness | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 + prefix | 945.3 | 319.6 / 641.0 | 80.1 | 0.5078 | 0.0156 | 0.5071 | 1/8 |
| FP8 + prefix | 1,147.9 | 171.2 / 591.7 | 52.3 | 0.4182 | 0.0189 | 0.3794 | 0/8 |
| FP8 + prefix + MTP | 698.0 | 165.6 / 360.2 | 39.0 | 0.6877 | 0.0115 | 0.4779 | 1/8 |

In this single pair, the FP8 arm showed 34.8% lower mean TPOT and 46.4% lower
median question latency. The batch took 21.4% longer and included one 960 s
question. Closeness was 0.1276 lower and exact fell by one pass. The engine meter rose from 38,332 to 45,454
generation tokens, while reported client output usage fell to 32,621 tokens.
Both meters recorded 34 requests. The absolute token-count discrepancy is
unresolved. The TPOT and measured batch-duration comparisons remain available.

Model loading memory decreased from 16.8 to 10.36 GiB. The sampled GPU peaks
were 22,360 MiB for BF16 and 22,266 MiB for FP8. The two memory measures use
different scopes. The FP8 startup needed a longer readiness window during
initial compilation. This overhead is outside the timed batches.
[vLLM online FP8 quantization](https://docs.vllm.ai/en/v0.22.0/features/quantization/fp8/#online-dynamic-quantization)

### BF16 + MTP startup

Speculation with one draft token loaded the same checkpoint and its MTP head.
The engine requested 2.43 GiB of KV cache for context length 65,536 and
reported 1.75 GiB available at the fixed 0.965 memory target. It exited before
the model endpoint became ready. The BF16 MTP arm has a deployment result
and no train quality or speed measurement. The combination uses the FP8
weight allocation to test whether the same MTP policy can serve this context.

### FP8 + MTP at the fixed context

The complete cold run used one speculative token per step and accepted
20,597 of 23,053 draft tokens (89.3%). In this paired observation, the MTP
batch was 39.2% shorter and mean TPOT was 25.4% lower than the FP8 prefix
batch. Observed server output throughput was 58.0% higher. The server
generated 43,669 tokens versus 45,454 for FP8 alone, a 3.9% decrease.
Client-reported output usage rose from 32,621 to 43,669.
The meters disagree on the absolute FP8 output count. The FP8 + MTP sampled
GPU peak was 22,140 MiB, with zero preemptions.

Paired Closeness increased by 0.0985 relative to FP8 alone and exact increased
from 0/8 to 1/8. Relative to BF16 + prefix at four clients, the combination
completed the batch 26.2% faster and Closeness was 0.0292 lower. This training
result became available after the validation candidate was frozen.

An earlier cutoff interrupted the final question while it was still
generating at about 33 tokens/s. Its seven completed questions and 93.5%
draft acceptance were diagnostics for the incomplete attempt. The completed
eight-question run supplies the table values and the paired score comparison.

## Paired validation

Before opening validation, four-client BF16 + prefix was frozen as the
challenger using the complete train runs. It had the highest completed
question throughput. Its train Closeness fell below the quality screen, so
validation tests the observed trade-off. Both arms use four clients and
independent fresh processes. The control uses BF16 with prefix caching
disabled. The challenger starts from an empty prefix cache. Evaluate all
13 validation questions, with an absolute Closeness loss tolerance of 0.03
and at most one fewer exact pass.

| Configuration | Completed | Batch s | Question p50 / p90 (s) | Questions/min | Spot compute USD/q | Closeness | Exact |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16, prefix disabled | 13/13 | 1,311.7 | 343.4 / 453.9 | 0.5947 | 0.0133 | 0.6005 | 1/13 |
| BF16 prefix cold | 13/13 | 3,670.4 | 962.8 / 2,331.5 | 0.2125 | 0.0372 | 0.5828 | 1/13 |

The observed paired Closeness change was −0.0177 and exact remained at 1/13.
Those values fell within the predetermined tolerance for this pair.
Closeness improved on four
questions, tied on four, and fell on five.

In this validation pair, the prefix arm showed p50 TTFT of 3.69 s versus
5.83 s and mean TPOT of 77.5 ms versus 84.9 ms. Its batch took 2.80× as long
and throughput was 64.3% lower. Both arms completed 41 server requests.
Engine-counted output was 157,382 tokens in the prefix arm versus 50,876 in
the control. Client-reported usage was 66,580 versus 44,147. The batch-time
ratio includes the difference in generated workload.

The candidate had a 38.4% prefix hit rate, mean request queue time of 0.185 s,
a sampled peak of 22,196 MiB, and zero preemptions. The control measured
4.23 s mean queue time, a 20,408 MiB peak, and one preemption. The
[validation metrics CSV](validation-metrics.csv) includes both complete
batches and the full measurement fields.

The first attempt reached its client time limit after three predictions.
Its final six in-window engine samples showed four requests still generating
at 52.0–52.4 tokens/s and zero queued requests. The longer-window rerun used
a fresh server and the identical 13 frozen inputs for the paired result.

## Scheduler token budget at four clients

The follow-up used the same dedicated Spot L4, pinned FP8 + prefix + one-token
MTP preset, four clients and eight frozen training questions. The control used
the engine default, which logged a scheduled token budget of 2,048. The
challenger set `--max-num-batched-tokens 4096` and logged a scheduled budget of
4,096. Each arm started with an empty prefix cache.

### Fixed-length replay

Both replays sent the same eight first `ExploreData` requests. Request hashes
and per-request input lengths matched. Each replay consumed 93,877 input
tokens and generated exactly 512 output tokens per request, 4,096 in total.
The client and engine agreed on the output count, and both recorded zero
preemptions.

| Scheduled budget | Batch s | Request p50 / p90 (s) | TTFT p50 / p90 (s) | Mean TPOT (ms) | Mean queue (s) | Output tok/s | Prefix hit rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2,048 (default) | 48.03 | 23.81 / 26.25 | 4.17 / 6.83 | 38.48 | 1.268 | 85.28 | 49.5% |
| 4,096 | 56.39 | 26.84 / 33.73 | 5.00 / 17.33 | 39.34 | 1.906 | 72.64 | 36.9% |

The 4,096 replay took 17.4% longer at the same output length. Output throughput
fell 14.8%. Mean TPOT rose 2.2%, while p90 TTFT and queue time rose more.
Prefix reuse also differed within the cold batches. This single replay pair
measures the effect on this workload and cannot isolate the contribution of
each observed timing change.

### Full harness comparison

Both arms scored all eight questions without harness errors. The harness
revision, scorer, tags, work orders and examples matched. The first 4,096
attempt reached its shutdown reserve after seven predictions with one
request still generating. The table uses the full cold 4,096 rerun in a
second boot window of the same Spot instance. The archived launch commands
for the two completed arms differ only in the token-budget flag.

| Scheduled budget | Batch s | Question p50 / p90 (s) | Questions/min | Est. compute USD/q | Closeness | Exact |
|---|---:|---:|---:|---:|---:|---:|
| 2,048 (default) | 930.01 | 179.30 / 745.13 | 0.5161 | 0.01531 | 0.5764 | 1/8 |
| 4,096 | 928.61 | 116.10 / 766.63 | 0.5169 | 0.01529 | 0.4169 | 0/8 |

| Scheduled budget | TTFT p50 / p90 (s) | Mean TPOT (ms) | Mean queue (s) | Server output tok/s | GPU peak (MiB) | Prefix hit rate | MTP acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2,048 (default) | 1.54 / 4.80 | 37.88 | 0.304 | 75.76 | 22,304 | 63.2% | 92.5% |
| 4,096 | 2.25 / 4.96 | 39.42 | 0.315 | 71.57 | 22,426 | 53.2% | 94.8% |

With 4,096, median question latency fell 35.2%, p90 rose 2.9%, and the
batch finished 1.4 s sooner. Throughput and estimated compute cost per
question changed by about 0.15%. The engine recorded 66,465 output tokens
across 30 requests versus 70,458 across 32 with the default. The client
meter also fell from 37,524 to 31,940 output tokens. The meters differ in
magnitude. Each arm recorded zero preemptions.

Closeness fell by 0.1596 and exact fell from 1/8 to 0/8. Closeness improved
on two questions, tied on three and fell on three. The replay was slower at
equal output length. The full batch used fewer tokens at 4,096 and ran at
lower server output throughput, with essentially unchanged batch time.
The earlier matching default run took 698.01 s and scored 0.4779 on identical
inputs. The fixed-length pair is the evidence for the budget's replay timing.
The scored pair illustrates how latency and scores can vary across batches.

The two successful VM windows totaled 59 min 37 s, including startup,
both replays, the incomplete attempt and shutdown. The observed VM time
corresponds to $0.47 of estimated Spot compute at $0.474072/h. Per-question
estimates use each scored batch's runtime. Attributed billed charges remain
unverified. The instance was verified `TERMINATED` after each window. Test
stayed sealed. See the [scheduler metrics CSV](scheduler-metrics.csv).

## BF16 weights with FP8 attention KV cache

The `mtp-fp8-kv` preset kept BF16 weights and one-token MTP while using FP8
attention KV with default scales. It served a synthetic request with 65,520
input tokens and 16 output tokens on the same Spot L4. `/v1/models` advertised
65,536 tokens, `/metrics` reported FP8 KV cache, and the full-context request
accepted all seven MTP draft tokens proposed during generation. The earlier
BF16 MTP attempt with the automatic, unquantized KV dtype needed 2.43 GiB of
KV cache with 1.75 GiB available and failed startup.

With automatic attention backend selection, FP8 KV allocated an engine-reported
88,291-token cache, but the first generation request returned HTTP 500 when
FlashInfer's Ninja build could not execute `cc1plus`. Setting Triton only for
the target left the MTP draft model using FlashInfer and reproduced the error.
Setting `TRITON_ATTN` for both target and draft passed both the chat smoke and
the full-context request. [vLLM FP8 KV cache](https://docs.vllm.ai/en/v0.22.0/features/quantization/quantized_kvcache/)
[vLLM draft backend selection](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/v1/spec_decode/llm_base_proposer.py#L1057-L1066)

### Cold training comparison at four clients

Both arms used the same target and draft Triton backends, one-token MTP,
prefix caching, the default scheduler budget and a fresh process. The model
revision, scorer, tags, work orders and examples matched. Both completed
8/8 with zero harness errors and zero preemptions. The launch commands
differed in weight quantization and KV dtype.

| Weights / attention KV | Batch s | Question p50 / p90 (s) | Questions/min | Est. compute USD/q | Closeness | Exact |
|---|---:|---:|---:|---:|---:|---:|
| FP8 / auto | 400.96 | 151.75 / 278.32 | 1.1971 | 0.00660 | 0.3743 | 0/8 |
| BF16 / FP8 | 1,734.14 | 346.95 / 1,023.28 | 0.2768 | 0.02855 | 0.5269 | 1/8 |

| Weights / attention KV | TTFT p50 / p90 (s) | Mean TPOT (ms) | Mean queue (s) | Server output tok/s | GPU peak (MiB) | Prefix hit rate | MTP acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP8 / auto | 1.75 / 9.50 | 37.72 | 0.539 | 80.65 | 20,558 | 64.1% | 88.7% |
| BF16 / FP8 | 2.97 / 9.75 | 51.02 | 0.750 | 45.09 | 22,280 | 51.4% | 89.6% |

The BF16-weight arm took 4.32 times as long and had 4.32 times the estimated
compute cost per question. It produced 78,184 engine-counted output tokens
versus 32,339 for FP8 weights, and mean TPOT was 35.3% higher. Client
counts also increased from 32,339 to 65,461. More generated work and slower
token generation both contributed to the longer batch. The BF16-weight arm
had 3.49 GiB available for KV cache and an engine-reported capacity of
174,762 tokens, compared with 8.39 GiB and 225,952 tokens for FP8 weights.

Mean Closeness improved by 0.1526. Three questions improved, three tied
and two fell. Exact increased by one question. This is a single paired
training batch and the comparison changes both precision settings. FP8 KV
made BF16 + MTP viable at 65,536 tokens. The table records the two deployments'
observed speed and cost at their respective output lengths.

The three VM windows totaled 62 min 49 s, including troubleshooting, smoke
requests, server startup and shutdown. Observed VM time corresponds to $0.50
of estimated Spot compute at $0.474072/h. Per-question estimates use scored
batch runtime. Attributed billed charges remain unverified. The dedicated
VM was verified `TERMINATED` after each window. Test stayed sealed. See the
[paired metrics CSV](kv-cache-metrics.csv).

## Decode bottleneck on FP8 + MTP

The replay used the same eight first `ExploreData` requests as the scheduler
experiment. Each arm began with an empty prefix cache on the same Spot L4 at
four clients. Request hashes and per-request input lengths matched. Each
arm read 93,877 prompt tokens and generated 4,096 tokens, exactly 512 per
request. The launch commands and vLLM startup logs confirm that the only
change in the unprofiled pair was CUDA Graph mode. Both used `VLLM_COMPILE`.

| CUDA Graph mode | Batch s | Request p50 / p90 (s) | Output tok/s | Mean TTFT (s) | Mean queue / prefill (s) | Mean TPOT (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Default | 47.96 | 23.77 / 26.16 | 85.40 | 3.99 | 1.36 / 2.39 | 38.36 |
| Off | 58.70 | 27.72 / 35.20 | 69.77 | 7.78 | 2.68 / 3.97 | 39.77 |

Disabling graphs lengthened the batch by 22.4%, while mean TPOT increased
3.7%. Mean queue and prefill time rose together with TTFT. Graphs helped
the end-to-end replay, and the per-token change in this pair was smaller.

In a separate replay with the default graph mode, the Torch profiler captured
256 engine iterations. The analyzer matched CPU and GPU annotations by
external ID and found a 15.99 s decode-only window spanning 238 steps with
four active requests. CUDA kernels and memory operations covered 99.54% of
the window. About 73.5 ms was uncovered, and the largest gap was 2.59 ms.
CUTLASS matrix multiply and FlashAttention split-KV kernels accounted for
95.6% of summed kernel durations in the window.

The concurrent Nsight Systems 2025.1.3 AD10x sampler covered the decode window
and recorded 15,991 samples per metric at 1 kHz. These are device-wide
cycle ratios. The DRAM metric represents the fraction of cycles in which
the interface was active reading or writing. [NVIDIA GPU metric definitions](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics-sampling)

| Decode-window hardware counter | Mean | p50 | p90 |
|---|---:|---:|---:|
| DRAM read activity | 74.4% | 78% | 97% |
| DRAM write activity | 5.2% | 4% | 11% |
| SM issue throughput | 4.2% | 3% | 8% |
| Tensor core activity | 11.0% | 5% | 35% |

The device stayed busy while the DRAM read interface was often near fully
active. The data point to DRAM read pressure as the stronger decode limiter
in this slice, with little visible device idle time available to recover by
reducing host launch gaps. Kernel-level byte attribution would require
per-kernel counters. The trace captures one early four-client slice,
and the latency table uses one unprofiled batch per setting. The profiled
replay took 134.18 s and is excluded from the latency comparison.

The Spot VM was verified `TERMINATED` after 14 min 01 s of observed runtime,
equivalent to $0.11 of estimated compute at $0.474072/h. Raw captures remain
in the private run store. The experiment used the train requests only. Test
stayed sealed. See the [trace analyzer](../profiling/decode_trace.py).

## MTP draft length at four clients

The two-token setting passed the 65,536-context endpoint, generation and
telemetry smoke checks. The timed comparisons used the same Spot L4, FP8
weights, prefix caching, automatic attention backend, CUDA Graphs and default
scheduler budget. The launch flag changed only MTP draft length. vLLM's
automatic hybrid attention block size was 528 for one draft and 544 for two.

### Fixed-length replay and mechanism

All replays used the same eight first training requests with four clients,
empty caches and exactly 512 output tokens per request. The request hashes,
prompt lengths and 4,096 engine-counted output tokens matched each run.
The second pair reversed the launch order. The initial pair tied in batch
latency within 0.02 s, so a fresh third pair confirmed the result.

| Pair | Draft tokens | Batch s | Output tok/s | Mean TPOT (ms) | Mean TTFT (s) | Request p90 (s) | Draft rounds |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 49.03 | 83.54 | 39.32 | 3.65 | 27.85 | 2,182 |
| 1 | 2 | 49.05 | 83.50 | 33.75 | 6.28 | 29.29 | 1,553 |
| 2, reversed | 1 | 48.54 | 84.38 | 39.01 | 3.90 | 26.82 | 2,165 |
| 2, reversed | 2 | 44.28 | 92.51 | 34.26 | 3.90 | 25.46 | 1,571 |
| 3, confirmation | 1 | 49.07 | 83.48 | 39.12 | 4.00 | 26.52 | 2,186 |
| 3, confirmation | 2 | 44.72 | 91.60 | 34.03 | 3.98 | 25.80 | 1,531 |

Two drafts reduced TPOT by 12.2–14.2%. Batch time tied in the first pair and
fell by 8.8% and 8.9% in the next two. There were zero preemptions across the
six runs. The two-token arm spent more time to first token in the first pair,
offsetting its TPOT gain. Prefix hit rates ranged from 49.4–49.8% for one
draft and 44.1–44.4% for two.

For 12,288 generated tokens per setting across the three replays, request-level
draft rounds fell from 6,533 to 4,655 (28.7%). At two drafts the first position
was accepted in 89.0% of rounds and the second in 75.0%. At one draft, the
first position was accepted in 87.9%. Separate 128-step Torch captures showed
110 pure-decode steps scheduling eight tokens across four requests at one
draft, and 109 scheduling twelve at two drafts. This demonstrates more
scheduled verification work per step and fewer request-level rounds for a
fixed output. An end-to-end DRAM read-volume estimate would require byte
counters across the replay. [vLLM speculative-decoding counters](https://github.com/vllm-project/vllm/blob/v0.22.0/vllm/v1/spec_decode/metrics.py#L110-L127)

### Full harness comparison

With lower TPOT in all three pairs, two batch wins above 1% and one near tie,
the confirmation criterion passed. Both scored arms then ran the same eight
training questions with four clients and an empty prefix cache. They matched
on frozen input fingerprints and completed 8/8 with zero harness errors or
KV preemptions.

| Draft tokens | Batch s | Question p50 / p90 (s) | Questions/min | Est. compute USD/q | Closeness | Exact |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 721.87 | 114.20 / 356.60 | 0.6649 | 0.01188 | 0.4246 | 0/8 |
| 2 | 331.51 | 104.30 / 167.21 | 1.4479 | 0.00546 | 0.4933 | 1/8 |

| Draft tokens | TTFT p50 / p90 (s) | Mean TPOT (ms) | Mean queue (s) | Server output tok/s | Output tokens | GPU peak (MiB) | Prefix hit rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.00 / 4.80 | 38.82 | 0.296 | 56.05 | 40,461 | 22,296 | 65.0% |
| 2 | 1.54 / 4.97 | 34.74 | 0.337 | 77.61 | 25,729 | 22,310 | 59.0% |

In this scored pair, the two-draft arm had 54.1% lower batch time and
estimated compute cost per question, 2.18× the questions per minute, and
10.5% lower mean TPOT. It generated 36.4% fewer tokens and served 31 model
requests versus 34. The measured batch difference reflects both token
production speed and the amount generated. The fixed-length replays supply
the timing comparison at matched output volume.

Closeness rose by 0.0687. Two questions improved, four tied and two fell.
Exact increased by one question. The quality difference comes from a single
paired batch. The matching one-draft configuration scored 0.5764 in the
earlier scheduler experiment, illustrating run-to-run variation on these
same inputs.

The VM was verified `TERMINATED` after both windows, totaling 48 min 36 s
and an estimated $0.38 of Spot compute at $0.474072/h. That includes the
smoke, replays, profiler runs, startup and shutdown. Per-question estimates
use the scored batch durations. Test stayed sealed. See the
[paired metrics CSV](mtp-width-metrics.csv).

## Run budget and interpretation

Before the scheduler follow-up, the approved Spot extension used 78 min 17 s
of VM runtime, including startup, server switching and shutdown. That phase
of the experiment used 7 h 17 min of cumulative VM runtime. Compute Engine
reported both dedicated VMs terminated.
Applying regional list rates to the observed instance durations gives about
$0.62 in added VM compute and $3.63 in total VM compute, before disk,
networking and credits. Actual Compute Engine charges by run remain
unverified. Both disks were retained and can still incur storage charges.
[Google Cloud G2 rates](https://cloud.google.com/products/compute/pricing/accelerator-optimized)

Each scored configuration comparison uses one measured batch per arm. The
MTP fixed-length replay has three pairs. Input fingerprints matched within the
paired comparisons. The test split stayed sealed.
