# Matched re-measurement: R0 vs final on one L4

## Execution record

Measured 2026-12-05 to 2026-12-07 on one Standard `g2-standard-8` with one L4,
`hpml-remeasure-2` in `us-central1-b` (zones a and c were out of L4 capacity).
The VM was stopped and restarted between sessions; every arm was primed once
after each boot and every batch used a fresh vLLM process. Runner revision
`b89222a` (before the Wave 3 transport retry), scorer `566b929`, frozen tags
SHA-256 `3d1d7a81…e6ab`, examples `examples-serving-train-frozen-v1`.

An earlier R0 attempt on a first VM (`hpml-remeasure`, us-central1-c) lost its
client connection on the last two questions when the VM reached its run-duration
limit. It was voided and deleted, per the no-resume rule.

| Arm | Batch 1: Closeness / active min | Batch 2: Closeness / active min | Mean Closeness | Mean active min | Terminal errors (both batches) |
| --- | --- | --- | ---: | ---: | --- |
| R0 | 0.486 / 50.5 | 0.378 / 93.5 | 0.432 | 72.0 | 5 context-length rejections, 1 client timeout |
| U (uniform 12,288 cap) | 0.585 / 49.3 | 0.451 / 107.6 | 0.518 | 78.5 | 1 aggregation |
| R0+A3 | 0.347 / 57.9 | 0.372 / 48.0 | 0.360 | 53.0 | 7 A3 preflight (prompt above 32,256), 3 aggregation |
| R0+A3+A5 | 0.536 / 32.1 | 0.516 / 31.5 | 0.526 | 31.8 | 1 aggregation |

No batch was resumed. R0 batches end with `complete: false` because the
checkpoint marks exception rows for resume; they are scored as zero, not
resumed. Fixed-output replays (8 frozen requests, 512 tokens):
13.91 tok/s (65K/S16, C1), 38.84 tok/s (65K/S16, C4) and 38.85 tok/s
(32K/S4, C4). The C1 replay JSON records `cuda_graphs: off`, which is the
replay script's default label; the server ran with default CUDA Graphs, and
the ledger row records `default`. Nsight GPU metrics (1 kHz, AD10x set) and
per-batch `gpu.csv` samples are kept in the private run store.
All rows: `remeasure-*` in [LEDGER.csv](LEDGER.csv).
