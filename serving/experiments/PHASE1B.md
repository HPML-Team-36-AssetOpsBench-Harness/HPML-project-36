# Phase 1B fixed-length replay

## Measured results

All six arms ran in one Spot VM session on a single NVIDIA L4 in South
Carolina. Northern Virginia Spot and on-demand allocations both returned
capacity errors. An earlier graph-off attempt on the South Carolina VM
completed, but a server shutdown timeout prevented its use in the matrix.
The full sequence restarted from arm one with a fresh VM session.

All arms matched the frozen payload, ordered prompt lengths, and 2,048
output tokens, with zero KV preemptions. Startup KV tokens and blocks come
from the corresponding launch log and vLLM cache configuration. Peak
memory is sampled during replay. TTFT and TPOT percentiles are interpolated
from histogram buckets with four observations per arm. The estimates are
coarse, especially for p95. Compute cost uses the South Carolina G2 Spot
list rate of USD 0.510832/hour and excludes startup and ancillary charges.
[Google Cloud Spot VM pricing](https://cloud.google.com/spot-vms/pricing)

| Arm | KV tokens | GPU KV blocks | Preemptions | Peak GiB | Batch s | Output tok/s | TTFT p50 / p95 ms | TPOT p50 / p95 ms | Accepted / round | USD / 1K out | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| base-c1-nograph | 130048 | 254 | 0 | 21.52 | 150.52 | 13.61 | 4167 / 7000 | 62.5 / 73.8 | — | 0.0104 | completed, zero KV preemptions |
| base-c1-graph | 126464 | 247 | 0 | 21.62 | 147.89 | 13.85 | 3750 / 4875 | 62.5 / 73.8 | — | 0.0102 | completed, zero KV preemptions |
| base-c4-65k | 126464 | 247 | 0 | 21.62 | 53.60 | 38.21 | 10000 / 19000 | 83.3 / 98.3 | — | 0.0037 | completed, zero KV preemptions |
| base-c4-32k | 70500 | 142 | 0 | 19.93 | 58.07 | 35.27 | 13333 / 19333 | 87.5 / 98.8 | — | 0.0040 | completed, zero KV preemptions |
| mtp1-c4-32k | 45590 | 96 | 0 | 19.91 | 66.57 | 30.76 | 15000 / 72000 | 58.3 / 73.3 | 0.90 | 0.0046 | completed, zero KV preemptions |
| mtp2-c4-32k | 42598 | 91 | 0 | 19.91 | 62.05 | 33.01 | 20000 / 72000 | 50.0 / 72.5 | 1.54 | 0.0043 | completed, zero KV preemptions |

Both BF16 MTP widths fit at 32,768, C4, and 16 max sequences. The four final
request lengths sum to 49,032 tokens, with a maximum of 12,300 per request.
That sum does not measure simultaneous KV occupancy. The engine's
preemption counters directly confirm feasibility for this replay even
with logged KV capacities of 45,590 and 42,598 tokens. No fallback was run.

MTP k=1 and k=2 lowered aggregate throughput by 12.8% and 6.4% against the
32K BF16 C4 control in this one-batch-per-arm comparison. Keep BF16 base,
prefix off, for Track 2. A 32K BF16 MTP server is feasible for the tested
workload and provides no reason to trigger the selective-FP8 diagnostic
for memory. Keep the full-harness context at 65,536 pending per-call
coverage.
