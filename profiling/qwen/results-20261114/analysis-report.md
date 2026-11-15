# Qwen GPU profiling: observed results

Source: exported Colab result bundle, completed 2026-11-14T05:56:49.289197+00:00. All 18 configurations completed: 90 timed measurements, no OOM. Eight notebook code cells executed without an error; executed notebook source matches the local notebook.

## Configuration and comparison

Qwen/Qwen2.5-3B-Instruct revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`, torch.float16, Tesla T4 (15637086208 bytes VRAM). Python 3.13.16; PyTorch 2.14.1+cu130; CUDA 13.0; Transformers 4.57.1. See environment.json and pip-freeze.txt for full versions. Model loading took 217.201 s and is excluded from timing.

Primary metric: synchronized generation wall time (lower is better), exactly 32 new tokens. Each configuration uses 2 warmups and 5 timed repetitions in one GPU allocation; configuration order randomized once with seed 20261114. Tokenization, loading, profiler and telemetry are excluded. Compare cache on/off at fixed eager attention; compare SDPA/eager with cache enabled. Effect sizes below are ratios of mean latency. Batching changes total throughput and batch latency.

## Numeric results

| Context | Batch | Eager no cache, s | Eager cache, s | SDPA cache, s | Cache speedup | SDPA speedup | Combined |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 1 | 2.619 ± 0.030 | 1.832 ± 0.032 | 1.440 ± 0.183 | 1.43× | 1.27× | 1.82× |
| 128 | 4 | 7.252 ± 0.005 | 2.075 ± 0.178 | 1.563 ± 0.030 | 3.50× | 1.33× | 4.64× |
| 512 | 1 | 7.557 ± 0.037 | 2.008 ± 0.194 | 1.529 ± 0.179 | 3.76× | 1.31× | 4.94× |
| 512 | 4 | 24.006 ± 0.780 | 2.689 ± 0.212 | 2.145 ± 0.169 | 8.93× | 1.25× | 11.19× |
| 2048 | 1 | 38.822 ± 0.130 | 2.897 ± 0.222 | 2.150 ± 0.180 | 13.40× | 1.35× | 18.06× |
| 2048 | 4 | 156.970 ± 0.153 | 6.085 ± 0.032 | 4.297 ± 0.123 | 25.80× | 1.42× | 36.53× |

## Trace evidence and interpretation

The separately instrumented 512-token, batch-1 traces contain actual CUDA kernel events. Eager/no-cache and SDPA/cache change two settings together, so the trace pair supports a combined comparison; the timing matrix isolates cache and SDPA effects. Operator tables show aten::mm CUDA time of 4.384s versus 821.472ms. SDPA uses a CUTLASS memory-efficient attention kernel on sm75; do not describe this run as FlashAttention-2. Kernel duration sums are not exclusive end-to-end phase timings. Profiler wrapper percentages can exceed 100%; do not add wrapper and child/operator/kernel times.

Caching avoids recomputing the full prior sequence for each new token. The large improvement at long context, alongside reduced matrix multiplication time in the combined trace, supports keeping caching enabled. SDPA provides an additional measured improvement at every tested batch/context pair. This single shared Colab allocation does not establish hardware-independent speedups or a roofline classification such as memory-bound versus compute-bound.

## Quality and limits

                sum  count
arm
eager_cache       6      6
eager_no_cache    6      6
sdpa_cache        6      6

All three arms returned the same correct labels on six public synthetic maintenance examples. This is a basic regression check, not AssetOpsBench accuracy, and does not establish output equivalence on real data. Raw predictions are in quality.csv.

These results concern Qwen2.5-3B local inference. They cannot be applied to the remote Qwen3.8-max API or end-to-end Stirrup latency/accuracy. Only one session/model-loading event was measured; no repeated allocations or benchmark task runs are available. Next, retain cache+SDPA as the measured local configuration and evaluate agent/tool compatibility before using the small model for scenario accuracy.
