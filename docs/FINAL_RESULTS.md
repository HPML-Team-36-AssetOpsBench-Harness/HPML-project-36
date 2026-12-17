# AssetOpsBench final results

We optimized the frozen label-once agent for Qwen 3.5 9B on a single NVIDIA L4. The runtime depends on how quickly the server generates tokens and how many tokens the agent needs to answer each question. We measured both with fixed-output replay and complete task runs. The selected configuration used per-call context budgeting, phase-specific generation caps, and findings compaction. [Full experiment appendix](HPML_EXPERIMENTS.md)

## 1. Profile the decode bottleneck

The BF16 baseline spent **66.19 s** decoding versus **5.23 s** on prefill for the mean request. Decode accounted for **92.7%** of prefill-plus-decode time. A separate Torch CUDA trace with BF16 and a cold prefix cache found substantial time in BF16 matrix-vector kernels. [BF16 decode profile](../serving/RESULTS.md#decode-profiling)

In a separate FP8 speculative-decoding trace with four active requests, kernel and memory activity covered **99.54%** of a 15.99-s decode window. Nsight Systems measured **74.4% mean DRAM read activity** and **4.2% mean SM issue throughput**. These device counters point to read pressure in that trace. The baseline profile establishes where the workload spent time. The hardware counters characterize a particular execution setting. [CUDA and Nsight measurements](../serving/RESULTS.md#decode-bottleneck-on-fp8--mtp)

The matched re-measurement repeated the hardware counters on the BF16 serving stack without speculation, using fixed-output replay of eight frozen requests with 512 tokens each on one `g2-standard-8` L4. While the GPU was busy (GR Active at least 50%, sampled at 1 kHz), mean DRAM read activity was **86.3%** (median **95%**) at one client and **63.5%** and **64.5%** (median **87%**) at four clients for the 65K/16-slot and 32K/4-slot servers. SM issue throughput was **8.5–11.3%**. [Nsight aggregates](results/remeasure-nsight.csv) · [Replay rows](../serving/experiments/LEDGER.csv#L84-L86)

## 2. Measure serving optimizations at fixed output length

Replay held request bodies and input lengths fixed and generated **512 tokens per request**. With an identical eight-request replay, the default CUDA Graphs policy took **47.96 s**, compared with **58.70 s** with graphs disabled. The scheduler comparison at 2,048 versus 4,096 tokens per step produced **48.03 versus 56.39 s**. With FP8 weights, increasing speculative draft length from one token to two lowered mean time per output token by **12.2–14.2%** in three fixed-output pairs. These tests measure the time to generate a fixed workload. [CUDA Graphs](../serving/RESULTS.md#decode-bottleneck-on-fp8--mtp) · [Scheduler budget](../serving/RESULTS.md#scheduler-token-budget-at-four-clients) · [Draft length](../serving/RESULTS.md#mtp-draft-length-at-four-clients)

![Fixed-length replay throughput and paired validation Closeness for speculative decoding.](figures/replay_vs_e2e_gap.png)

In the separate BF16 replay, three speculative drafts peaked at **61.06 tok/s** with eight offered clients. The full-task panel shows the two-draft configuration versus speculation off at four clients and four slots. The two Val pairs lost **0.06209** and **0.12762** Closeness, respectively. [Figure PDF](figures/replay_vs_e2e_gap.pdf) · [Replay and paired Val results](../serving/experiments/WAVE2B.md)

## 3. Check the complete agent workload

Full-agent runs use the same scored questions and allow generated lengths and retries to vary. In the BF16 prefix-caching pilot, median time to first token improved from **5.83 to 3.69 s**, while engine-counted output rose from **50,876 to 157,382 tokens** and full batch time rose from **1,311.7 to 3,670.4 s**. In the FP8 pilot, time per token fell, but the batch took longer and scored lower. With phase caps and compaction fixed, raising clients and slots from four to eight shortened mean Val time from **29.27 to 20.11 minutes** and reduced Closeness from **0.60152 to 0.51757**. The resulting serving selection uses four clients and four vLLM sequence slots, BF16, the default CUDA Graphs policy, and prefix caching and speculative decoding off. [Prefix-caching pair](../serving/RESULTS.md#paired-validation) · [Precision pilot](../serving/RESULTS.md#decode-ablations-at-four-clients) · [Concurrency comparison](../serving/experiments/WAVE2C.md#val-13--c4s4-versus-c8s8)

### Reduce the amount of work generated

| Cumulative configuration | Change | Val batches | Mean Closeness (range) | Mean active min (range) |
| --- | --- | ---: | ---: | ---: |
| Label-once baseline | Original exploration and code-writing workflow | 1 | 0.50608 | 103.62 |
| Per-call context budget | Fit each rendered request inside a 32,256-token envelope | 1 | 0.51633 | 33.62 |
| **Phase caps and findings compaction** | Cap exploration and writing separately. Compact oversized exploration findings. | **6** | **0.58561** (0.50415–0.64992) | **28.41** (22.84–32.35) |
| Phase caps and compaction with a concise writer | Ask for a brief schema-mapping plan before writing code | 4 | 0.53231 (0.47552–0.55475) | 22.75 (15.98–32.21) |

![Cumulative configurations on Val-13, with individual batches, means, and observed ranges.](figures/val_ablation_path.png)

The first two configurations use 65K BF16 with four clients and 16 sequence slots. The last two use warm 32K BF16 with four clients and four slots. Both arms of the matched writer comparison are included. The plotted means describe each configuration across completed comparison blocks. The matched tests quantify individual changes. [Figure PDF](figures/val_ablation_path.pdf) · [Run grouping and results appendix](HPML_EXPERIMENTS.md#detailed-output-budget-comparisons)

The baseline batch in this table resumed after an interruption, and the batches span several VM sizes. The matched re-measurement below repeats four configurations on one VM without resuming.

### Matched same-VM re-measurement

All eight batches ran on one Standard `g2-standard-8` L4 in `us-central1-b` with BF16, four clients, thinking off, temperature 0, the frozen Val-13 inputs and scorer `566b929`. Each configuration ran twice in the order baseline, uniform cap, context budget, phase caps, phase caps, context budget, uniform cap, baseline. Every batch used a fresh vLLM process and none resumed. The uniform-cap control sets the same 12,288-token ceiling that the context budget uses, for every request, without reference to prompt length.

| Configuration | Server | Closeness (batches) | Mean Closeness | Active min (batches) | Mean active min | Terminal errors (both batches) |
| --- | --- | --- | ---: | --- | ---: | --- |
| Label-once baseline | 65K, 16 slots | 0.486, 0.378 | 0.432 | 50.5, 93.5 | 72.0 | 5 context-length rejections, 1 client timeout |
| Uniform 12,288-token cap | 65K, 16 slots | 0.585, 0.451 | 0.518 | 49.3, 107.6 | 78.5 | 1 aggregation |
| Per-call context budget | 65K, 16 slots | 0.347, 0.372 | 0.360 | 57.9, 48.0 | 53.0 | 7 context-budget preflight, 3 aggregation |
| **Phase caps and findings compaction** | **32K, 4 slots** | **0.536, 0.516** | **0.526** | **32.1, 31.5** | **31.8** | **1 aggregation** |

![Matched same-VM re-measurement: two batches per configuration and their means.](figures/matched_remeasure.png)

On this VM, the selected configuration averaged **31.8** active minutes versus **72.0** for the baseline, a **2.26×** ratio of means. The context-budget preflight rejections came from prompts of about 37K tokens, above its 32,256-token envelope. In fixed-output replay at four clients, the 65K/16-slot and 32K/4-slot servers produced **38.84** and **38.85 tok/s**. [Figure PDF](figures/matched_remeasure.pdf) · [Execution record](../serving/experiments/REMEASURE.md#execution-record) · [Ledger rows](../serving/experiments/LEDGER.csv#L76-L86)

### Matched tests of each output control

Adding per-call context budgeting reduced Train-32 output from **337,436 to 203,602 tokens** and increased Closeness from **0.38733 to 0.53431** under the same serving preset. At fixed serving settings on one L4, adding phase caps and findings compaction reduced Train output by **33.63%** and increased paired Closeness by **0.06098**. [Context-budget comparison](../serving/RESULTS.md#32-question-train-ablation) · [Matched phase-caps comparison](../serving/experiments/WAVE2C.md#train-32--a5-gate-passed)

An instrumented Train batch attributed **74.8%** of writer output to the reasoning field. A concise writer passed the six-client Train screen, with **36.21%** less total output and a paired Closeness change of **−0.00769**. Two same-VM Val ABBA comparisons at four clients and four slots disagree on time but agree on output:

| Comparison | VM, runner | Output tokens | Active min | Closeness (pairs) | Terminal errors | Predeclared gates |
| --- | --- | ---: | ---: | ---: | --- | --- |
| First ABBA | earlier L4 VM, `0ec9a71` | **−23.6%** | 29.23 → 27.81 (**−4.85%**) | −0.06665 (−0.077, −0.056) | 0 → 1 | all three missed |
| Second ABBA | `g2-standard-16`, `8ad3b21` | **−40.9%** | 32.47 → 18.08 (**−44.3%**) | +0.02480 (−0.082, +0.132) | 1 → 0 | all three passed |

The concise writer reduced output in all four of its paired batches. The time saving appears to depend mainly on whether a batch contains one long-output question: at four clients and 13 questions, the other questions finish early and a single long question runs alone on the GPU. In the second comparison, one question in the first control batch ran for 28.0 of its 30.0 active minutes, and the longest question in either concise-writer batch ran for about 10 minutes. We have not checked per-question timings for the first comparison, so the tail explanation is unconfirmed there. Both Closeness differences lie within the batch-to-batch range of the frozen configuration on Val-13 (0.462–0.650), and the error counts differ by one, so neither comparison detects a quality effect. The configuration was frozen and Test-19 was run once before the second comparison; we did not change it. [Writer profile](../serving/experiments/WAVE3B.md#train-32-anatomy-and-cutoff-replay) · [Train screen](../serving/experiments/WAVE3C.md#measured-stage-1--train-32) · [First ABBA batches](results/a6-c4-val-abba.csv) · [Second ABBA record](../serving/experiments/A6_ABBA.md#execution-record)

## 4. Frozen Test sign-off

The frozen configuration used **one L4, BF16, 32K context, four clients and four sequence slots**, with the default CUDA Graphs policy, prefix caching and speculative decoding off, and the context budget, phase caps, and findings compaction enabled. It scored **0.54722 Closeness on Test-19** in **35.41 active minutes**, with **19/19 error-free** and **2/19 exact**. Estimated active compute was **$0.02652 per question**. The 12-question non-kind-B subset scored **0.60729**. [Official sign-off and cost definition](../serving/RESULTS.md#single-l4-test-sign-off)

[Complete HPML experiment appendix](HPML_EXPERIMENTS.md) · [Hosted and Stirrup reference results](HPML_EXPERIMENTS.md#hosted-agent-reference-and-workflow-ablations) · [Overleaf tables](tables/tables.tex) · [Run IDs and source index](HPML_EXPERIMENTS.md#artifact-index)
