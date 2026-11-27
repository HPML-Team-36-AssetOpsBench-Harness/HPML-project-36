# AssetOpsBench serving experiments

These runs evaluate vLLM serving changes on the existing label-once harness from main.
The deployment builds on PR #11. The original benchmark data, model replies, generated
counting code, profiler traces, and billing records remain in the private run store.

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

Prefix caching cut median TTFT by 68.5% and mean prefill from 5.23 s to 2.36 s
cold and 2.28 s warm. The cold and warm groups produced the same answers and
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

Four clients delivered 2.95× as many completed questions per minute as the
one-client cold prefix run and reduced estimated run compute per question by
66.1%. Server token throughput was 2.73× higher and the workload generated
7.4% fewer tokens. Concurrent processing explains most of the batch speedup.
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

FP8 reduced mean TPOT by 34.8% and median question latency by 46.4%. A single
960 s question extended the batch, which took 21.4% longer. Closeness fell
0.1276 and exact fell by one pass. The engine meter rose from 38,332 to 45,454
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

### FP8 + MTP bounded attempt

The combined preset started at context length 65,536 with one speculative
token per step. It finished seven questions before reaching its measured
window, which reserved VM time for validation. A final in-run snapshot showed
30,187 accepted draft tokens out of 32,277 (93.5%), 62,484 generated tokens,
and zero preemptions. Each of the final six in-window engine samples showed
one active request, no queued requests, and 32.3–33.5 generated tokens/s.
The client cutoff interrupted active generation. The eight-question batch
has no official completion time or score.

A separate offline scorer check on the seven completed IDs gave partial
Closeness 0.6756 and exact 1/7. BF16 + prefix scored 0.5795 and 1/7 on the
same seven, and FP8 + prefix scored 0.4336 and 0/7. These scores are
conditional on the completed subset. The combination was excluded from
training throughput ranking and validation selection.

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
| BF16 prefix cold | 3/13 at cutoff | — | — | — | — | — | — |

The completed BF16 control had p50 TTFT 5.83 s, mean TPOT 84.9 ms, mean
request queue time 4.23 s, sampled peak 20,408 MiB, and one preemption.
The [validation metrics CSV](validation-metrics.csv) contains this complete
batch and its detailed vLLM measurements.

The candidate reached its 18.9-minute client window with three predictions
completed. Its last in-run snapshot showed 54,786 generated tokens, a 44.4%
prefix hit rate, and zero preemptions. The final six in-window engine samples
showed four active requests, no queued requests, and 52.0–52.4 generated
tokens/s, so the client cutoff occurred while the server was still generating.
The official scorer gave 0.7463
Closeness and 0/3 exact on these three completed IDs. The BF16 control gave
0.7517 and 0/3 on the same subset. The partial subset cannot determine the
predeclared 13-question quality check. The validation choice remains frozen.

## Run budget and interpretation

The experiment used 5 h 59 min of cumulative VM runtime, including setup and
startup failures. Compute Engine showed the dedicated VMs terminated. Pricing
that observed runtime at the published regional Spot and on-demand rates
gives approximately $3.01 in VM compute, before disk, networking and credits.
No attributable Compute Engine item was available in the project billing
report at the time of the check. Both disks were retained and can still incur
storage charges.
[Google Cloud G2 rates](https://cloud.google.com/products/compute/pricing/accelerator-optimized)

The complete comparisons use one measured batch per condition on fixed
questions. Their differences describe this workload. Seed replication and
independent runs would be needed to quantify repeatability. The next complete
comparisons need a fresh 13-question run for the frozen validation candidate
and a fresh eight-question FP8 + MTP batch. The test split stays sealed.
