# HPML Final Project: AssetOpsBench Harness

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui
> **Mentor:** Dr. Dhaval Patel, IBM Research



---

## Team Information

- **Team ID:** 36
- **Team Name (optional):** HPML Team 36 AssetOpsBench Harness
- **Members:**
  - Yifan Jiang (yj2996, GitHub: @yfanjIANG): implemented token budgets and tested the concise writer on the L4
  - Stan Wan (zw3258, GitHub: @stanzixinwan): vLLM serving on GCP, matched same-VM comparison, W&B dashboard
  - Zhangcheng Kang (zk2329, GitHub: @ZhangchengCharles): FP8 comparison, test baseline, run-to-run noise analysis, identified potential dataset issue
  - Zixuan Kang (zk2325, GitHub: @AlexK020908): label-once harness, small-model fixes, held-out accuracy study

### Contribution Statements

*Each member writes their own statement, 2 to 4 sentences: what you built or measured, which files, and which workflow steps you led.*

- **Yifan Jiang:** I built the single-L4 benchmark and fixed-length replay tools (`profiling/serving_bench.py` and `profiling/serving_replay.py`) so we could measure server speed separately from how much text the agent generated. I profiled decoding and tested how batching, prefix caching, and speculative decoding affected throughput and answer quality. I led the token budget experiments (steps 04–07), added separate limits for exploration and code generation in `common/lm.py`, and tested a more concise code writer. I ran the final configuration on all 19 test questions and wrote up the profiling and serving results in the report.
- **Stan Wan:** I built and ran the project's self-hosted serving stage, deploying Qwen 3.5 9B with vLLM on one GCP L4 GPU and setting up the matched baseline and optimized configurations (`configs/baseline_r0.env`, `configs/optimized_final.env`). I diagnosed the bottleneck as decode-bound and memory-bandwidth-limited (decode was 92.7% of request time), then measured serving optimizations such as speculative decoding, prefix caching, scheduler budget and the per-call context budget, keeping only the ones that held up in paired same-VM runs. The final configuration cut active batch time from 72.0 to 31.8 minutes (2.27×) and GPU energy per question by 56%, with no observed loss in closeness. In the report I wrote Sec. III-H to III-K, the serving parts of Sec. IV, and the section on rejected optimizations (Sec. V).
- **Zhangcheng Kang:** I conducted the FP8 quantization experiments, measured the Test-19 baseline, and performed statistical noise analysis (`serving/experiments/FP8_ABBA.md`, `TEST_BASELINE.md`, and `profiling/noise_analysis.py`). I also evaluated GEPA prompt optimization on the Stirrup agent (`stirrup-gepa` branch), though failed. I identified and reported (which took significant amount of time) to the mentor about the potential inconsistencies in the mentor-provided private scenarios, including mismatches between questions and their ground-truth answers (can't be enclosed here due to data confidentiality). I also edited the presentation slides substantially.
- **Zixuan Kang:** I built the label-once harness (`harness/tagging.py`, `label_once.py`, `run.py`), which tags all 1,076 notes once and then writes counting code for each question, and led steps 01–08 for the workload part. I adapted it to Qwen 3.5 9B with worked examples, exact sample rows, a string check and tag helper functions (`harness/examples.py`, `aggregate.py`). I froze the data split, ran the accuracy study against the reference agent on the 32 validation and test questions (`splits/`, `evaluation/run_final.py`), and tested GEPA prompt optimization and a term dictionary, which gave no reliable gain (`optimize/`, `harness/dictionary.py`). With Claude Code's help, I put together the first version of the slides and the harness parts of the report.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/HPML-Team-36-AssetOpsBench-Harness/HPML-project-36 |
| Experiment-tracking dashboard (public) | [https://wandb.ai/HPML-DHAVAL-08/HPML_DHAVAL_PROJECT](https://wandb.ai/HPML-DHAVAL-08/HPML_DHAVAL_PROJECT) |
| Final report | [`deliverables/Team36_HPML_Final_Report.pdf`](deliverables/) |
| Final presentation | [`deliverables/Team36_HPML_Final_Presentation.pptx`](deliverables/) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

AssetOpsBench asks agents to answer questions such as how many work orders describe a particular component failure. Our label-once agent runs on Qwen 3.5 9B and reuses one set of labels for all 1,076 work-order notes, so every question shares the same tags. We target **inference** on a single NVIDIA L4 with 24 GB of memory. The bottleneck is decoding, which took 92.7% of prefill and decode time in the BF16 pilot: the runtime depends on how quickly the server generates tokens and how many tokens the agent needs to answer each question.

---

## 2. Model and Setup

- **Model:** Qwen 3.5 9B (`Qwen/Qwen3.5-9B`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`), BF16 weights, thinking off, temperature 0.
- **Framework:** vLLM 0.22.0 (CUDA 12.9 wheel) with PyTorch 2.11.0+cu129 on the server; DSPy 3.4.1 harness client on Python 3.12. Server versions are pinned in [`serving/vm/benchmark.env`](serving/vm/benchmark.env), client versions in [`requirements.txt`](requirements.txt) and `uv.lock`.
- **Dataset:** 64 private AssetOpsBench counting scenarios from IBM Research over 1,076 work-order notes, split 32 Train / 13 Val / 19 Test ([`splits/splits.json`](splits/splits.json), IDs only). The scenarios are not public and are not in this repository; access goes through the project mentor. The harness reuses MaintIE-style tags generated once by Claude Sonnet 5.
- **Changes from the upstream implementation:** our [AssetOpsBench fork](https://github.com/HPML-Team-36-AssetOpsBench-Harness/AssetOpsBench) provides the official scorer used through [`evaluation/aob_scorer.py`](evaluation/aob_scorer.py). The reference agent is Stirrup; the label-once harness in [`harness/`](harness/) is our own.
- **Hardware:** 1x NVIDIA L4 24 GB on a GCP `g2-standard-8` VM (Spot for Val experiments, Standard for the Test sign-off), reached through an IAP SSH tunnel. The harness client and scorer run locally.

---

## 3. Baseline, Bottleneck and Optimizations

- **Label-once baseline:** label-once harness on the L4, BF16, 65,536-token context, 16 vLLM sequences, 4 clients, prefix caching off, no phase-specific output caps ([`configs/baseline_r0.env`](configs/baseline_r0.env)). Val-13 Closeness 0.506.
- **Bottleneck:** decoding. In the BF16 pilot, decoding accounted for 92.7% of prefill and decode time (66.19 s per request versus 5.23 s for prefill). In a separate PyTorch trace, BF16 matrix-vector kernels took 7.39 of the 11.56 s of total kernel time. During single-client replay, DRAM read activity averaged 86.3% and instruction issue throughput averaged 11.3% over samples with at least 50% graphics engine activity. This pattern suggests that reading weights slowed decoding at low concurrency. We did not measure bandwidth for individual kernels. See [Decode profiling](serving/RESULTS.md#decode-profiling), [Decode bottleneck on FP8 + MTP](serving/RESULTS.md#decode-bottleneck-on-fp8--mtp) and the [Nsight aggregates](docs/results/remeasure-nsight.csv).

The measured effects come from [experiment results](serving/RESULTS.md).

| Hypothesis | Optimization | Measured effect |
| --- | --- | --- |
| At each decoding step, requests in a batch can share the same weight reads | Client concurrency 1 → 4 (prefix cache on, pilot) | Question throughput 2.95×, estimated compute per question −66% |
| Every question repeats a long fixed prompt (about 60k prompt tokens per question), so it can be cached ([midpoint report](docs/midpoint-report/midpoint_report.tex)) | Prefix caching (BF16, Val-13, 4 clients) | Batch 22 → 61 min, about 3× output tokens, Closeness 0.601 → 0.583 |
| Decoding is limited by memory bandwidth, and FP8 weights reduce the bytes read per step ([midpoint report](docs/midpoint-report/midpoint_report.tex)) | Online FP8 weights | Fixed-length batch time −34.3% (3 pairs); Closeness 0.625 → 0.474 on 10 Train questions |
| Verifying two draft tokens together could save enough decoding steps to shorten a full run | MTP speculative decoding, 1 → 2 drafts | Replay TPOT −12 to −14%; on Val-13, k=2 minus MTP off Closeness −0.095 (2 pairs) |
| Exploratory: compare the vLLM default with a larger budget | Scheduler token budget 2,048 → 4,096 | Replay batch time +17% |
| Diagnostic, run as part of the decode profiling | CUDA Graphs off | Replay batch time +22% |
| BF16 with MTP could not start at 65,536 tokens: it needed 2.43 GiB of KV cache and had 1.75 GiB ([startup](serving/RESULTS.md#bf16--mtp-startup)) | FP8 attention KV cache (BF16 weights, MTP) | Scored pilot 4.3× as long as FP8 weights with unquantized KV |
| A long prompt plus a fixed output limit can exceed the context window, so reduce the allowance when the two together would pass 32,256 tokens | Per-call output budget from input length | Train-32 Closeness 0.387 → 0.534, client output tokens −40% |
| Long notes from exploration can crowd the code out of the context window | Phase caps and findings compaction on top of the context budget | Train-32 Closeness +0.061, client output tokens −33.6% |
| More concurrent requests should raise throughput, as in the first row | 32K context, 4 clients / 4 slots vs 8 clients / 8 slots | 8 clients / 8 slots 20.11 vs 29.27 active min, Closeness 0.518 vs 0.602 (2 repeats each) |

---

## 4. Results Summary

The single-L4 study progressively limits generated work. Each configuration
keeps the harness optimizations above it. Val-13 means include completed batches from
the matched writer comparison. [Cumulative ablation](docs/FINAL_RESULTS.md#3-check-the-complete-agent-workload)

| Configuration | Change | Val batches | Mean Closeness | Mean active min |
| --- | --- | ---: | ---: | ---: |
| Label-once baseline | Use the original exploration and code-writing workflow | 1 | 0.50608 | 103.62 |
| Per-call context budget | Cap output based on the rendered prompt length | 1 | 0.51633 | 33.62 |
| **Phase caps and findings compaction** | Limit exploration and writing separately. Compact oversized findings. | **6** | **0.58561** | **28.41** |
| Phase caps and compaction with a concise writer | Ask for a shorter reasoning plan before generating code | 4 | 0.53231 | 22.75 |

With four clients and four sequence slots, two same-VM ABBA comparisons of the
concise writer agree that it cuts output tokens (−23.6% and −40.9%) but disagree
on time (−4.85% and −44.3%), likely because a single long-output question can set a
batch's time. Neither detects a Closeness change beyond batch-to-batch noise. The frozen
phase-caps and compaction configuration scored **0.54722 on Test-19** in
**35.41 min** at **$0.02652/q** estimated active compute. It finished **19/19
error-free**, with **2/19 exact** and **0.60729 Closeness** on the 12
non-kind-B questions. [Matched writer results](docs/FINAL_RESULTS.md#matched-tests-of-each-output-control) · [Test sign-off](serving/RESULTS.md#single-l4-test-sign-off)

### Matched baseline versus optimized on one VM

Two batches per configuration on one Standard `g2-standard-8` L4 (`us-central1-b`), BF16, four clients,
Val-13, a fresh vLLM process per batch and no resumed batches. Baseline is the label-once workflow at
65K context and 16 slots; optimized is the frozen configuration (context budget, phase caps and findings
compaction at 32K and four slots). Values are means of the two batches.

| Metric | Baseline | Optimized | Change | Source |
| --- | ---: | ---: | --- | --- |
| Val-13 Closeness | 0.432 (0.486, 0.378) | 0.526 (0.536, 0.516) | +0.095 | [ledger](serving/experiments/LEDGER.csv#L76-L83) |
| Active batch time | 72.0 min (50.5, 93.5) | 31.8 min (32.1, 31.5) | 2.27× shorter | [ledger](serving/experiments/LEDGER.csv#L76-L83) |
| Client output tokens per batch | 140,317 | 78,477 | −44.1% | [ledger](serving/experiments/LEDGER.csv#L76-L83) |
| Terminal errors (both batches) | 6 | 1 | | [execution record](serving/experiments/REMEASURE.md#execution-record) |
| TTFT p50 | 5.12 s | 5.46 s | | [system CSV](docs/results/remeasure-system.csv) |
| TPOT p50 | 87.7 ms | 86.9 ms | | [system CSV](docs/results/remeasure-system.csv) |
| Effective output throughput | 33.1 tok/s | 41.2 tok/s | +24% | [system CSV](docs/results/remeasure-system.csv) |
| Mean GPU utilization while active | 99.9% | 99.9% | | [system CSV](docs/results/remeasure-system.csv) |
| Peak GPU memory | 22,138 MiB | 22,134 MiB | | [system CSV](docs/results/remeasure-system.csv) |
| GPU energy per question | 6.64 Wh | 2.93 Wh | −56% | [system CSV](docs/results/remeasure-system.csv) |
| Active compute per question | $0.0788 | $0.0348 | −56% | active minutes × $0.853624/h ÷ 13 |

Fixed-output replay on the same VM (eight frozen requests, 512 tokens): 13.91 tok/s at one client and
38.84 tok/s at four clients for the baseline server, 38.85 tok/s at four clients for the optimized server.
Mean DRAM read activity while busy was 86.3%, 63.5% and 64.5%. [Nsight aggregates](docs/results/remeasure-nsight.csv)

The second concise-writer ABBA (one Standard `g2-standard-16`, runner `8ad3b21`) measured
32.5 → 18.1 active minutes, 70,309 → 41,579 output tokens and Closeness 0.508 → 0.533, with per-pair
Closeness changes of −0.082 and +0.132. The first ABBA measured 29.2 → 27.8 minutes and 0.578 → 0.512.
[Both comparisons](docs/FINAL_RESULTS.md#matched-tests-of-each-output-control) · [A6 ABBA record](serving/experiments/A6_ABBA.md#execution-record)

### Results & Experimental Archive

| Resource | Contents |
| --- | --- |
| [Final results](docs/FINAL_RESULTS.md) | Single-L4 profiling, fixed-output replay, full-task evaluation, and Test sign-off |
| [HPML experiment appendix](docs/HPML_EXPERIMENTS.md) | Full comparisons, diagnostics, hosted reference, and source index |
| [Serving results](serving/RESULTS.md) | Detailed serving measurements and historical comparisons |
| [Experiment ledger](serving/experiments/LEDGER.csv) | Aggregate run configurations and metrics |
| [Exposure log](docs/exposure-log.md) | Data and evaluation exposure history |

---

## 5. Repository Structure

```
.
├── README.md
├── LICENSE
├── requirements.txt        # pinned client dependencies (exported from uv.lock)
├── pyproject.toml, uv.lock # uv project definition and lock file
├── configs/                # baseline_r0.env, optimized_final.env
├── scripts/                # run_*.sh and Windows run_*.ps1, private-data hook installers
├── harness/                # label-once agent harness (DSPy) and its CLI, harness.run
├── evaluation/             # scenario loading, official scorer bridge, sealed Test runner
├── profiling/              # serving benchmark, fixed-length replay, vLLM metrics, W&B logger
├── serving/                # vLLM server on a GCP L4: VM scripts, presets, RESULTS.md, experiments/
├── common/                 # model adapters, timing and token meters, paths
├── knowledge/              # public MaintIE category list used as reference text
├── fsiq/, optimize/        # FailureSensorIQ GEPA reproduction and earlier harness experiments
├── splits/                 # scenario IDs per split
├── docs/                   # design notes, harness results, exposure log
├── results/                # pointers to result tables, figures/
└── deliverables/           # final report PDF and presentation
```

The template's `src/` corresponds to `harness/`, `evaluation/`, `profiling/` and `common/`.

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/HPML-Team-36-AssetOpsBench-Harness/HPML-project-36.git
cd HPML-project-36
uv sync --locked                      # or: python -m venv .venv && pip install -r requirements.txt
sh scripts/install-hooks.sh           # pre-commit guard against private data
```

On Windows (PowerShell), the client side runs natively; only the vLLM server needs Linux:

```powershell
git clone https://github.com/HPML-Team-36-AssetOpsBench-Harness/HPML-project-36.git
cd HPML-project-36
uv sync --locked
powershell -ExecutionPolicy Bypass -File scripts\install-hooks.ps1
```

Git for Windows runs the hook with its bundled `sh`; the hook uses `python`, `py` or
`python3`, whichever works. Set `$env:PYTHONUTF8 = "1"` in the shell (or system-wide) so
console output and any file opened without an explicit encoding use UTF-8.

**Requirements:** Python 3.12, a GCP project with one L4 (24 GB) for the server, and
Docker for the AssetOpsBench CouchDB. See the [server setup script](serving/vm/setup.sh).

### 6.2 Data

The scenarios are private to IBM Research and are not distributed. With access, set
`SCENARIO_DATA_DIR`, `ASSETOPSBENCH_DIR` and `HARNESS_OUT_DIR` in `.env` from
[`.env.example`](.env.example), and start the fork's CouchDB from that checkout with
`docker compose -f src/couchdb/docker-compose.yaml up -d`.

Private data rules:

- Scenario files (questions, manifests, ground truth) and trajectories stay outside this repository.
- Every look at scenario content is logged in [`docs/exposure-log.md`](docs/exposure-log.md), IDs only.
- The pre-commit hook blocks scenario data, trajectories, `.env`, API keys and files over 2 MB.

### 6.3 Baseline and Optimized Runs

Start the vLLM server on the VM with the launch line each script prints, open the
IAP tunnel, and set `VLLM_BASE_URL=http://127.0.0.1:8000/v1`, `TAGS_FILE` (frozen
tags) and `EXAMPLE_RUNS` (frozen Train example runs).

```bash
bash scripts/run_baseline.sh      # configs/baseline_r0.env on Val-13
bash scripts/run_optimized.sh     # configs/optimized_final.env on Val-13
```

On Windows, the PowerShell scripts take the same configs and environment variables:

```powershell
$env:VLLM_BASE_URL = "http://127.0.0.1:8000/v1"; $env:TAGS_FILE = "..."; $env:EXAMPLE_RUNS = "..."
powershell -ExecutionPolicy Bypass -File scripts\run_baseline.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_optimized.ps1
powershell -ExecutionPolicy Bypass -File scripts\run_config.ps1 configs\r0_a3.env
```


### 6.4 Evaluation

Scores use the official AssetOpsBench scorer (exact match and mean Closeness). The
19 Test questions are sealed; the one-time sign-off procedure is
[`serving/experiments/TEST_SIGNOFF.md`](serving/experiments/TEST_SIGNOFF.md) through
[`evaluation/run_final.py`](evaluation/run_final.py).

```bash
uv run --with pytest pytest -q    # unit tests
```

### 6.5 Profiling

Use `profiling/serving_replay.py` for fixed-length replays,
`profiling/vllm_metrics.py` for vLLM metrics, and `profiling/decode_trace.py` for Nsight Systems traces.

### 6.6 Quickstart: Headline Result

With the server up as in 6.3, this reproduces the optimized Val-13 row of the matched
comparison in Section 4. On one `g2-standard-8` L4 the two re-measurement batches took
32.1 and 31.5 active minutes, plus about 5 minutes to prime and restart the server.

```bash
export VLLM_BASE_URL=http://127.0.0.1:8000/v1
export TAGS_FILE=<HARNESS_OUT_DIR>/inputs/tags_7ccdb395dec00f7c.json   # frozen tags, SHA-256 3d1d7a81…e6ab
export EXAMPLE_RUNS=examples-serving-train-frozen-v1                   # run folder under HARNESS_OUT_DIR
bash scripts/run_optimized.sh
```

The scenarios, frozen tags and example runs are private (Section 6.2), so this step needs
access through the project mentor.

**Checkpoints:** not needed; weights are pulled from Hugging Face at the pinned revision.

---

## 7. Experiment Tracking

- **Dashboard:** [https://wandb.ai/HPML-DHAVAL-08/HPML_DHAVAL_PROJECT](https://wandb.ai/HPML-DHAVAL-08/HPML_DHAVAL_PROJECT) (public)
- **Platform:** Weights & Biases. [`profiling/wandb_ledger.py`](profiling/wandb_ledger.py) uploads every row of [`serving/experiments/LEDGER.csv`](serving/experiments/LEDGER.csv) as one run: configuration (GPU, dtype, context length, sequence slots, clients, machine type, zone, warm compile cache, split), all numeric ledger metrics, and, where a per-batch `gpu.csv` exists, GPU utilization, memory and power curves trimmed to the batch window. [`profiling/wandb_log.py`](profiling/wandb_log.py) logs a single private run directory. Neither uploads scenario text or answers.
- **Run tags:** `baseline` (label-once baseline without output caps, and the one-client base replay), `optimized` (R0+A3+A5 at four clients and four slots on Val and Test), `ablation` (everything else). Runs are grouped by experiment wave (`phase3`, `wave2c`, `wave3c`, `remeasure`, …); interrupted or resumed batches also carry `interrupted-or-resumed`. The matched same-VM re-measurement is group `remeasure`.
- **Reproduce the upload:** `uv run --locked --with wandb python -m profiling.wandb_ledger` after `wandb login`, with `WANDB_ENTITY`, `WANDB_PROJECT` and `HARNESS_OUT_DIR` set.
- **Baseline versus optimized:** the `remeasure` [run group](https://wandb.ai/HPML-DHAVAL-08/HPML_DHAVAL_PROJECT/groups/remeasure) holds the matched same-VM comparison. Runs `remeasure-r0-1` and `remeasure-r0-2` are tagged `baseline`; `remeasure-final-1` and `remeasure-final-2` are tagged `optimized`.

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** the baseline and optimized runs answered the same 13 Val questions with the official scorer, frozen inputs and temperature 0, in two batches each. Failed questions scored zero.

| Check | Baseline | Optimized | Tolerance | Result |
| --- | ---: | ---: | --- | --- |
| Mean Val-13 Closeness | 0.432 | 0.526 | drop of at most 0.020 | within tolerance (+0.095) |
| Terminal errors, both batches | 6 | 1 | no new errors | within tolerance |

The baseline had five context-length errors and one timeout. The final configuration had one aggregation error. With two batches per configuration, the 95% interval for the Closeness change is −0.024 to +0.213 ([noise analysis](docs/results/noise-comparisons.csv)). That interval includes zero.

**Observations:**

- **Shorter output.** Replay throughput stayed near 39 tokens/s for both four-client servers. On full questions, shorter notes and separate output limits cut generation by 44%, and the batch took 31.8 minutes instead of 72.0.
- **Energy.** Average GPU power stayed at 71.9 W in all four runs, so the shorter runtime also explains the drop from 6.64 to 2.93 Wh per question.
- **Concurrency.** Raising clients and sequence slots from four to eight cut validation time from 29.27 to 20.11 minutes. Mean Closeness fell from 0.602 to 0.518, more than the 0.020 drop we allowed.
- **Prefix caching.** It cut median TTFT from 5.83 to 3.69 s, but the server recorded 157,382 output tokens with caching and 50,876 without it. The batch with caching took 2.8 times as long.
- **Concise writer.** It produced fewer tokens in all four pairs, but the time saving was 4.85% on one VM and 44.3% on another. In the second comparison, one question took 28 of the original writer's 30 minutes.

![Matched same-VM comparison: each open marker is one run of the same 13 questions, and filled markers are two-run means.](docs/figures/matched_remeasure.png)

![Active time against Closeness for the selected configurations on Val-13.](docs/figures/val_pareto_frontier.png)

**Known limitations to address:** the hosted-API harness numbers used thinking on while
the L4 runs used thinking off; several answer keys are under review with the mentor.

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| ChatGPT, Codex, Claude Code | Learning aid: clarification of project background | AssetOpsBench repo, mentor-provided private scenarios, this repo & project instruction files | We tried to understand well. |
| Codex, Claude Code | Debugging, generating skeleton code, running experiments, and making result tables and documents | `scripts/`, `harness/`, `serving/`, `profiling/`, `evaluation/`, `optimize/`, `common/`, `docs/`, test files | Check unit tests; result re-run and repeated; checked number in the report against the result files |
| Codex, Claude Code | Git operations: drafting commit messages, pushing branches, and opening PRs with descriptions | Git history and PR descriptions | Check successful commit, push and PRs |
| ChatGPT, Claude | Polishing prose that we drafted first, in the slides and the report | `deliverables/Team36_HPML_Final_Report.pdf`, `deliverables/Team36_HPML_Final_Presentation.pptx`, proposal, progress report | We verified technical claim and results |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE).

```bibtex
@misc{team36_2026hpml,
  title  = {An Agent Harness for Ambiguous Maintenance Questions on L4 GPU},
  author = {Jiang, Yifan and Wan, Stan and Kang, Zhangcheng and Kang, Zixuan},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/HPML-Team-36-AssetOpsBench-Harness/HPML-project-36}
}
```

**Contact:** open a GitHub Issue.

## References

- [Project docs folder on Google Drive](https://drive.google.com/drive/u/1/folders/1c4cUCWx95JF3zMCbSTAhLh00JtQ0nHYU) (team access)
- Our AssetOpsBench fork: https://github.com/HPML-Team-36-AssetOpsBench-Harness/AssetOpsBench
- Upstream AssetOpsBench: https://github.com/IBM/AssetOpsBench
