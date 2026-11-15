# profiling/

HPML track: profile an evaluation run and a GEPA run (LLM inference, MCP tool calls, evaluation), then optimize the bottleneck (batched/parallel rollouts, vLLM serving, prefix caching, quantization). Report wall-clock time, throughput, GPU utilization and cost before and after.

## Recorded midpoint measurements

- [Qwen2.5-3B notebook](qwen/HPML_Qwen_GPU_Profiling.ipynb) and [observed GPU results](qwen/results-20261114/analysis-report.md): Tesla T4, FP16, 18 configurations, 90 measurements, two warm-ups and five repetitions per configuration.
- [API timing and completion experiments](../docs/experiments/2026-11-midpoint/README.md): original Stirrup/Qwen API baseline and separate longer-budget recovery.

These measurements establish a starting point. They do not profile an AssetOpsBench GEPA run or demonstrate an end-to-end small-model agent speedup. Large raw CUDA traces remain outside Git; compact operator tables and trace summaries are included.
