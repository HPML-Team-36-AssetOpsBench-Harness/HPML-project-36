# Figure catalog

## figures/generation-latency.png
Purpose: distinguish cache and attention effects across input lengths and batch sizes. Source: inference_raw.csv; means ± sample SD, n=5 per point, log y-axis. Observe widening no-cache cost at long context and lower SDPA/cache times. Decision: keep cache enabled and test SDPA as the local backend. Fixed 32-token generation; no claim about agent accuracy or other GPUs.

## figures/throughput-memory.png
Purpose: expose throughput/memory tradeoffs rather than judging batching only by latency. Source: the same 90 measurements; mean total output-token throughput, maximum allocated-memory peak across five repeats, no uncertainty bands. Observe how batch 4 increases cache-enabled throughput with additional memory. Decision: select batching only under a stated latency and memory budget. Allocated memory is not reserved memory or total nvidia-smi usage.
