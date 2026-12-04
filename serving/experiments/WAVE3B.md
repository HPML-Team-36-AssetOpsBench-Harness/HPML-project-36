# Wave 3B · Single-L4 diagnostics and Train-32

Base commit `40f45ad`. Measurements are restricted to the frozen Train-32
cohort.

**December 4, 2026 outcome** · GCP returned capacity errors for all 33
Standard placements across the four configured regions, 11 attempts each at
`g2-standard-8`, `g2-standard-12`, and `g2-standard-16`. No VM was
allocated and no GPU measurements were possible. Project inventory checks
found zero run-owned VMs, disks, snapshots, temporary routers, or NATs.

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

| Comparison against packed `k=0` | Coverage required | Max / mean logit difference | Top-1 flips / first mismatch |
| --- | --- | --- | --- |
| Generic `k=0` | Decode-only `q_len=1`, packed flag off | Unmeasured | Unmeasured |
| `k=2` and `k=3` | Verification widths 3 and 4 with observed draft rejection | Unmeasured | Unmeasured |
| Mixed batch | Prefill with a one-token decode, and speculative verification with a non-speculative one-token decode | Unmeasured | Unmeasured |
| Controlled preempt and replay | One forced preemption after four committed tokens, with prefix caching off | Unmeasured | Unmeasured |

The probe compares full-vocabulary raw target logits through the first greedy
token mismatch, including that position. After a mismatch, later positions
have different histories and are excluded. It reports coverage so a mixed
batch or draft rejection can be confirmed. The packed flag is the first
runtime check. A candidate override requires exact greedy parity on the probe
and at least 50 aggregate output tok/s on the frozen Track 1A four-request
replay before it can enter the Train sweep.
The L4 gate was blocked at allocation, so no override was tested or promoted.

## Train-32 anatomy and cutoff replay

| Metric | Historical Wave 2C reference | Wave 3B |
| --- | ---: | --- |
| Client output tokens | 153,661 in 115 replies | Unmeasured |
| Exploration / writer output tokens | 67,772 / 85,889 | Unmeasured |
| Length finishes | 6 exploration / 1 writer | Unmeasured |
| DSPy field and code/fence boundaries | Raw responses unavailable | No Train responses captured |
| Completion marker and closing-fence savings | Unmeasurable from saved checkpoints | Tested on synthetic fixtures only |

Use the original server token IDs and assign each token to the span containing
its first byte, with omitted special tokens counted explicitly. Field and
fence counts are two views of the same tokens. Post-marker size is an
overlapping diagnostic. Compare the code after the same DSPy parser and
harness cleanup before and after each candidate cut. The offline replay does
not execute generated code or repeat the model call.

## Concurrency sweep

| Arm | Wave 3B aggregate output tok/s | Active wall time | KV preemptions |
| --- | ---: | ---: | ---: |
| Wave 2C BF16 C4/S4 reference | 36.15 | 70.84 min | 0 |
| Wave 3B BF16 C4/S4 | Unmeasured | Unmeasured | Unmeasured |
| Wave 3B BF16 C5/S5 | Unmeasured | Unmeasured | Unmeasured |
| Wave 3B BF16 C6/S6 | Unmeasured | Unmeasured | Unmeasured |

Use a warm model on one Standard L4 throughout. Use fresh 32,768-context
engines with cache utilization 0.965 and prefix caching disabled. If the
remaining Train sweep would exceed the 90-minute limit, screen C5/S5 and
C6/S6 with the same 8–12 Train replay requests and run one full Train-32 on
the fastest zero-preemption screen. Report screen and full-run timings at
their respective workload sizes.
