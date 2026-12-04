# Wave 3B · Single-L4 diagnostics and Train-32

Base commit `40f45ad`. Measurements are restricted to the frozen Train-32
cohort.

**Initial December 4, 2026 placement** · GCP returned capacity errors for all 33
Standard placements across the four configured regions, 11 attempts each at
`g2-standard-8`, `g2-standard-12`, and `g2-standard-16`. No VM was
allocated and no GPU measurements were possible. Project inventory checks
found zero run-owned VMs, disks, snapshots, temporary routers, or NATs.

**Expanded placement** · The first cycle allocated one `g2-standard-12`
Standard VM in `us-central1-c` after 14 capacity errors. The remaining
Standard placements and Spot fallback were unnecessary. The VM reported one
NVIDIA L4. Pricing comparisons normalize active runtime to the Iowa Standard
`g2-standard-8` list rate of USD 0.853624312/hour. The allocated
`g2-standard-12` list rate was USD 1.000416348/hour.
[Google Cloud pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized)

## Signature check

| Predictor | DSPy output fields | Termination |
| --- | --- | --- |
| Exploration | `exploration_code` | ChatAdapter completion marker |
| Final writer | `reasoning`, then `aggregation_code` | ChatAdapter completion marker |
| JSON fallback | The same fields as the failed ChatAdapter call | JSON parser and normal model termination |

The final writer wraps its signature in DSPy `ChainOfThought`. Qwen
thinking-off does not remove the explicitly requested DSPy `reasoning`
field. The historical 8,485-token figure covers only the last saved writer
field per scenario. The 85,889 historical writer tokens include 51 attempts
and cannot be apportioned between those fields or response tails.

## Numerical equivalence and override gate

| Comparison against packed `k=0` | Observed coverage | Max / mean absolute logit difference | Top-1 flips / first mismatch |
| --- | --- | --- | --- |
| Generic `k=0`, decode-only | `q_len=1` with packed flag off | 0.37500 / 0.03395 | 0 / none |
| `k=2`, speculative row in otherwise isolated decode | Five width-3 verification steps. Four of ten draft tokens were rejected or discarded. | 0.54443 / 0.04192 | 0 / none |
| `k=3`, speculative row in otherwise isolated decode | Four width-4 verification steps. Four of twelve draft tokens were rejected or discarded. | 0.75000 / 0.04194 | 0 / none |
| Packed `k=0`, mixed prefill and decode | Two steps combined prefill with a one-token decode | 0.21875 / 0.01332 | 0 / none |
| `k=3` batch, non-speculative row | One width-1 control step co-scheduled with width-4 verification. That position had max 0.25000 and mean 0.03612. | 0.68750 / 0.04196 across 12 positions | 0 / none |
| Packed `k=0`, controlled preemption and replay | One forced preemption after four committed tokens and one scheduler resume, with prefix caching off | 0.21875 / 0.01456 | 0 / none |

The probe compares full-vocabulary raw target logits through the first greedy
token mismatch, including that position. After a mismatch, later positions
have different histories and are excluded. It reports coverage so a mixed
batch or draft rejection can be confirmed. Each comparison used twelve decoded
positions on one frozen Track 1A Train prompt whose minimum baseline top-1
margin was 0.375. The banked comparisons used about 152 seconds of measured
probe time. Initial compilation and probe-driver retries added startup time.
Generic `k=0` in a mixed batch also matched every token (max 0.34375, mean
0.03344). The `k=2` speculative row matched the isolated `k=2` result in a
confirmed mixed step.

The packed flag changed logits without changing greedy tokens in this
probe. The source-level dispatch differences and measured drift did not
identify a greedy mismatch to target with a runtime override. No patched
`k=3` throughput gate was run. Phase B uses MTP off.

## Train-32 anatomy and cutoff replay

| Metric | Historical Wave 2C reference | Wave 3B |
| --- | ---: | --- |
| Client output tokens | 153,661 in 115 replies | **174,775 in 118 replies**, reconciled to engine usage |
| Exploration / writer output tokens | 67,772 / 85,889 | 72,630 / 102,145 |
| DSPy fields across all replies | Raw responses unavailable | `exploration_code` 71,898, writer `reasoning` 76,418, writer `aggregation_code` 24,663, protocol/other 1,687, omitted special 109 |
| Code and surrounding visible text | Raw responses unavailable | 83,200 in parsable unfenced code fields, 71,233 before those fields, 4,873 after them, 15,360 in responses without an attributable code span |
| Pre-fence, fenced code, post-fence, and visible post-marker tokens | Raw responses unavailable | **0, 0, 0, 0**. No reply had an eligible completed code fence. |
| Length finishes | 6 exploration / 1 writer | 6 exploration at 3,072 and 3 writer at 6,144 |
| Completion marker replay | Unmeasurable from saved checkpoints | **108/108** identical extracted code. **108 tokens saved (0.062%)**, zero length finishes avoided. |
| Closing-fence replay | Unmeasurable from saved checkpoints | **Zero eligible code-field matches**. All seven incidental closing fences were in writer reasoning and cutting at any of them failed DSPy parsing. |

Writer reasoning accounted for **74.8% of writer output**. The marker was
present in 108 ChatAdapter stops. The nine length finishes and one successful
JSON fallback had no marker. All modeled marker savings came from the
final `<|im_end|>` token, with no visible post-marker text. Four writer
replies used seven code fences inside reasoning, containing 1,502 tokens.

| Train case / call | Phase | Repeated 4-grams | Repeated 8-grams | Parsed Python | `wonum` key / known ID literals |
| --- | --- | ---: | ---: | --- | --- |
| 10 / 1 | Explore | 70.32% | 62.71% | Yes | 0 / 0 |
| 26 / 1 | Explore | 36.33% | 18.17% | No | 0 / 0 |
| 26 / 2 | Explore | 32.10% | 15.40% | Yes | 0 / 0 |
| 22 / 3 | Writer | 81.58% | 78.64% | Yes | 0 / 0 |
| 22 / 4 | Writer | 80.92% | 77.99% | Yes | 0 / 0 |
| 38 / 4 | Writer | 43.40% | 17.26% | No | No code field |
| 39 / 1 | Explore | 72.24% | 61.79% | No | 0 / 0 |
| 23 / 1 | Explore | 91.98% | 89.98% | Yes | 0 / 0 |
| 23 / 2 | Explore | 79.86% | 72.30% | No | 0 / 0 before lexer stopped |

Repeated n-gram fractions use original server token IDs and count all
windows beyond the first occurrence. The literal column uses Python string
and number tokens in the code field, matched against the frozen Train case’s
work-order IDs. Parser validity does not imply successful code execution.

The audit uses original server token IDs and assigns each token to the span containing
its first byte, with omitted special tokens counted explicitly. Field and
fence counts are two views of the same tokens. Post-marker size is an
overlapping diagnostic. Compare the code after the same DSPy parser and
harness cleanup before and after each candidate cut. The offline replay does
not execute generated code or repeat the model call.

## Concurrency sweep

| Arm | Output tok/s | Active wall time | Startup KV tokens | Peak KV occupancy | Queue p95 | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12-request C4/S4, warm | 38.34 | 160.26 s | 124,121 | 43.37% | 12.00 s | 0 |
| 12-request C5/S5 | 37.93 | 161.99 s | 121,638 | 55.33% | 13.50 s | 0 |
| 12-request C6/S6 | **48.64** | **126.32 s** | 124,121 | 65.06% | 17.00 s | 0 |
| 12-request C4/S4, initial calibration | 38.15 | 161.07 s | 71,990 | 75.00% | 8.50 s | 0 |
| Wave 2C full Train-32 C4/S4 reference | 36.15 | 70.84 min | 124,121 | — | — | 0 |
| Wave 3B full Train-32 C4/S4 | 37.99 | 76.67 min | 71,990 | — | 111.00 s | 11 |
| Wave 3B full Train-32 C6/S6 | **54.01** | **50.66 min** | 124,121 | — | 3.625 s | 1 |

All replay arms used one replacement Standard `g2-standard-12` in
`us-east4-c` with the same GPU, driver, and package versions as the
first VM. Each replay used three copies of the four frozen requests and
generated 512 tokens per request. Engines used MTP off, 32,768 context,
0.965 memory utilization, and prefix caching disabled. KV occupancy was
sampled approximately twice per second. Queue p95 comes from vLLM’s
histogram. The warm C4/S4 control was repeated after the initial compiler
startup produced a smaller KV cache. C6/S6 was **26.9% faster** than warm
C4/S4 and was the only full Train-32 candidate dispatched.

The C4/S4 Train engine reported 71,990 startup KV tokens. Wave 2C reported
124,121 for the same launch arguments on another VM. The Wave 3B run saved
all 32 generation records and terminal vLLM metrics before a scorer import
failed. The controller removed the first VM on exit. The local scorer
recovered all 32 results from checkpoints with no new generation after
clearing the harness’s inherited `PYTHONPATH`. Final C4/S4 Closeness was
0.513275 with 3/32 exact. Normalized active VM cost was USD 1.09083.

C6/S6 finished all 32 questions without a terminal error and used 164,161
completion tokens, 6.07% fewer than C4/S4. It used **33.93% less active
wall time** and cost about USD 0.721 in normalized active VM time. Mean
Closeness was **0.519834**. The paired change was **+0.006559** with
10 wins, 11 ties, and 11 losses. The percentile bootstrap interval across
paired questions was [−0.07742, +0.10265] using 10,000 samples and seed 0.
Exact results were 2/32 versus 3/32. This single run does not establish
quality equivalence. The full C6/S6 run also had one preemption despite zero
in the replay screen.

The official scoring revision, per-question input digests, harness options,
and server command with the slot count masked matched across the paired
Train runs. The VM zone, startup KV capacity, concurrency, and capture
setting differed. The wall-time difference describes those measured runs.
Active time excludes provisioning, engine startup, and final scoring.

Both temporary VMs and their attached disks, snapshots, routers, and NATs
were verified absent after the runs. No Val or Test workload was opened.
