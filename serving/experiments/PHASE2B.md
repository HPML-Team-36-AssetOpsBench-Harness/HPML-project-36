# Phase 2B · 32K serving presets on one L4

## Measured results · December 2, 2026

All six arms ran on one `g2-standard-8` Spot VM in `us-east1-c` at
runner commit `c8a87f8`. The first placement stopped during setup before
any replay. The measurement VM booted from a temporary snapshot of the
stopped Phase 2A source. Every arm matched the frozen payload, the four
ordered prompt lengths, and 2,048 client and engine output tokens.
Cleanup verified deletion of both temporary VMs and boot disks, the
temporary setup NAT, and the boot snapshot.
Cost estimates use the South Carolina G2 Spot list rate of $0.510832/h
and exclude startup and ancillary charges.
[Google Cloud G2 pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized)

| Arm | Startup KV tokens | Peak running / waiting | Queue p95 s | TTFT p50 / p95 ms | TPOT p50 / p95 ms | Accepted / round | KV preemptions | Peak GiB | Output tok/s | USD/1K output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| base-c4-s16 | 70500 | 4 / 3 | 14.00 | 10000.00 / 19000.00 | 87.50 / 98.75 | — | 0 | 19.93 | 35.80 | 0.0040 |
| mtp2-c4-s4 | 44470 | 3 / 3 | 38.00 | 15000.00 / 72000.00 | 58.33 / 73.33 | 1.60 | 1 | 19.89 | 31.43 | 0.0045 |
| mtp2-c3-s4 | 88473 | 3 / 2 | 9.00 | 7500.00 / 19000.00 | 50.00 / 72.50 | 1.55 | 0 | 21.64 | 37.97 | 0.0037 |
| mtp2-c2-s4 | 88473 | 2 / 1 | 2.40 | 6250.00 / 9500.00 | 41.67 / 70.00 | 1.63 | 0 | 21.64 | 37.23 | 0.0038 |
| mtp2-c4-s4-warm | 88473 | 4 / 3 | 14.00 | 10000.00 / 19000.00 | 50.00 / 72.50 | 1.68 | 0 | 21.64 | 54.22 | 0.0026 |
| fp8-mtp2-c4-s4 | 165712 | 4 / 3 | 14.00 | 13333.33 / 19333.33 | 37.50 / 48.75 | 1.62 | 0 | 19.94 | 54.62 | 0.0026 |

The running and waiting columns are independently sampled maxima. Queue,
TTFT and TPOT percentiles are histogram estimates from four requests per
arm. C2 and C3 include the client-side scheduling delay and tail for the
same four requests in their batch throughput. Server queue means for
base, first C4 MTP, C3 MTP, C2 MTP, warm C4 MTP, and FP8 MTP were 4.80,
12.28, 2.46, 0.51, 4.84, and 4.91 seconds respectively.

**BF16.** The first MTP S4 startup increased KV capacity from the
historical S16 value of 42,598 to 44,470 tokens, below the 49,032-token
demand proxy. That C4 arm recorded one preemption. C3 and C2 used the
identical launch command and reported 88,473 startup KV tokens after
the compile cache was warm. The additional same-command C4 replay
confirmed 88,473 tokens and zero preemptions at 54.22 tok/s. The first
startup had 1.79 GiB available for KV and the warm startup had 3.55 GiB.
These runs distinguish preemption from admission stalls. The warm
C4 arm still showed 14.0 s queue p95, and C3 and C2 also showed waiting.

**Selective FP8 negative result.** The L4 model inspection showed
`Fp8PerTensorOnlineLinearMethod` on target MLP and full-attention
linears. The GDN projections, target LM head and MTP draft showed no
quantization method tags with BF16 configured. FP8 beat 35.27 tok/s
and the fresh 35.80 tok/s control. It recorded zero KV preemptions
and a 14.0 s queue p95 despite a 165,712-token startup KV pool. The
zero-admission-stall requirement blocked Train-10 and Train-32.
One selective FP8 attempt was used.

**Phase 3 preset.** Use `R0 + A3` with `base`, BF16, C4,
`MAX_LEN=32768`, `MAX_SEQS=16`, prefix caching off, MTP off,
automatic KV dtype and the benchmark defaults for graphs, scheduler
and GPU utilization. Every BF16 MTP arm missed the admission gate.
Phase 2B measured fixed replay throughput. Train quality at this 32K
preset remains a Phase 3 measurement.
