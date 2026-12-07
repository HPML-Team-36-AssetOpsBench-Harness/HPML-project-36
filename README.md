# HPML Final Project: AssetOpsBench Harness

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui
> **Mentor:** Dr. Dhaval Patel, IBM Research

<!-- TODO(team): every "TODO(team)" marker below is a part the team writes itself
     (course AI Use Policy). Delete each marker once its section is written. -->

---

## Team Information

- **Team ID:** 36
- **Team Name (optional):** HPML Team 36 AssetOpsBench Harness
- **Members:**
  - Yifan Jiang (yj2996, GitHub: @yfanjIANG): TODO(team) main contribution
  - Stan Wan (zw3258, GitHub: @stanzixinwan): TODO(team) main contribution
  - Zhangcheng Kang (zk2329, GitHub: @yfanjIANG): TODO(team) main contribution
  - Zixuan Kang (zk2325, GitHub: @AlexK020908): TODO(team) main contribution

### Contribution Statements

*Each member writes their own statement, 2 to 4 sentences: what you built or measured, which files, and which workflow steps you led.*

- **Yifan Jiang:** TODO(Yifan)
- **Stan Wan:** TODO(Stan)
- **Zhangcheng Kang:** TODO(Zhangcheng)
- **Zixuan Kang:** TODO(Zixuan)

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/HPML-Team-36-AssetOpsBench-Harness/HPML-project-36 |
| Experiment-tracking dashboard (public) | TODO(team): public W&B link |
| Final report | [`deliverables/Team36_HPML_Final_Report.pdf`](deliverables/) |
| Final presentation | [`deliverables/Team36_HPML_Final_Presentation.pptx`](deliverables/) |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

TODO(team): 2 to 4 sentences. Workload: the label-once agent harness answering
AssetOpsBench maintenance counting questions with Qwen 3.5 9B. Target: **inference**
on one NVIDIA L4. Name the bottleneck and why it matters.

---

## 2. Model and Setup

- **Model:** Qwen 3.5 9B (`Qwen/Qwen3.5-9B`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`), BF16 weights, thinking off, temperature 0.
- **Framework:** vLLM 0.22.0 (CUDA 12.9 wheel) with PyTorch 2.11.0+cu129 on the server; DSPy 3.4.1 harness client on Python 3.12. Server versions are pinned in [`serving/vm/benchmark.env`](serving/vm/benchmark.env), client versions in [`requirements.txt`](requirements.txt) and `uv.lock`.
- **Dataset:** 64 private AssetOpsBench counting scenarios from IBM Research over 1,076 work-order notes, split 32 Train / 13 Val / 19 Test ([`splits/splits.json`](splits/splits.json), IDs only). The scenarios are not public and are not in this repository; access goes through the project mentor. The harness reuses MaintIE-style tags generated once by Claude Sonnet 5.
- **Changes from the upstream implementation:** our [AssetOpsBench fork](https://github.com/HPML-Team-36-AssetOpsBench-Harness/AssetOpsBench) provides the official scorer used through [`evaluation/aob_scorer.py`](evaluation/aob_scorer.py). The reference agent is Stirrup; the label-once harness in [`harness/`](harness/) is our own.
- **Hardware:** 1x NVIDIA L4 24 GB on a GCP `g2-standard-8` VM (Spot for Val experiments, Standard for the Test sign-off), reached through an IAP SSH tunnel. The harness client and scorer run locally.

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline (R0):** label-once harness on the L4, BF16, 65,536-token context, 16 vLLM sequences, 4 clients, prefix caching off, no output caps ([`configs/baseline_r0.env`](configs/baseline_r0.env)). Val-13 Closeness 0.506.
- **Bottleneck:** TODO(team). Profiler evidence to cite: decode was about 93% of prefill-plus-decode time in the BF16 baseline profile; see [Decode profiling](serving/RESULTS.md#decode-profiling) and [Decode bottleneck on FP8 + MTP](serving/RESULTS.md#decode-bottleneck-on-fp8--mtp).

The Measured column is copied from [`serving/RESULTS.md`](serving/RESULTS.md). The Hypothesis and Predicted columns are TODO(team).

| Hypothesis | Optimization | Measured effect |
| --- | --- | --- |
| TODO | Client concurrency 1 → 4 (prefix cache on, pilot) | Question throughput 2.95×, estimated compute per question −66% |
| TODO | Prefix caching (BF16, Val-13, 4 clients) | Batch 22 → 61 min, about 3× output tokens, Closeness 0.601 → 0.583 |
| TODO | Online FP8 weights | Fixed-length batch time −34.3% (3 pairs); Closeness 0.625 → 0.474 on 10 Train questions |
| TODO | MTP speculative decoding, 1 → 2 drafts | Replay TPOT −12 to −14%; on Val-13, k=2 minus MTP off Closeness −0.095 (2 pairs) |
| TODO | Scheduler token budget 2,048 → 4,096 | Replay batch time +17% |
| TODO | CUDA Graphs off | Replay batch time +22% |
| TODO | FP8 attention KV cache (BF16 weights, MTP) | Scored pilot 4.3× as long as FP8 weights with unquantized KV |
| TODO | A3: per-request output budget from input length | Train-32 Closeness 0.387 → 0.534, client output tokens −40% |
| TODO | A5: phase caps and findings compaction (with A3) | Train-32 Closeness +0.061, client output tokens −33.6% |
| TODO | 32K context, C4/S4 vs C8/S8 | C8/S8 20.11 vs 29.27 active min, Closeness 0.518 vs 0.602 (2 repeats each) |

---

## 4. Results Summary

The primary frozen L4 sign-off uses **R0 + A3 + A5 at C4/S4** from `40f45ad`,
with 32K BF16, MTP off, and prefix caching off. [Frozen configuration](configs/optimized_final.env)

| Metric | Baseline (R0) | Optimized | Change | Source |
| --- | --- | --- | --- | --- |
| Val-13 Closeness | 0.50608 (1 batch) | **0.60152** (2 Wave 2C repeats), **0.58928** (4 Wave 2C/3C repeats) | +0.09544 for Wave 2C | [Track 2](serving/RESULTS.md#13-question-val-quality), [Wave 2C](serving/RESULTS.md#wave-2c--a5-and-bf16-concurrency) |
| Val-13 active batch time | 103.6 min (resumed run, descriptive) | 29.3 min (mean of 2) | TODO(team) | same |
| Val-13 client output tokens | 86,182 | 67,421 / 67,302 | about −22% | same |
| Val-13 KV preemptions | 5 | 0 / 0 | | same |
| Test-19 Closeness | — | **0.54722** single-shot, **0.60729** on 12 non-kind-B, 2/19 exact, 19/19 error-free | — | [Test sign-off](serving/RESULTS.md#single-l4-test-sign-off) |
| Test-19 active batch time and cost | — | **35.41 min**, **$0.02652/q** estimated active compute | — | [Test sign-off](serving/RESULTS.md#single-l4-test-sign-off) |
| Peak GPU memory | TODO | TODO | | [`serving/*-metrics.csv`](serving/) |

**Measurement method:** TODO(team): runs per arm, warm-up (compile-cache priming), fresh vLLM process per arm, fixed-length 512-token replays for serving speed, and how active time and cost were computed.

### Post-sign-off Wave 3 · Train and Val

The four-path Gated DeltaNet probe measured **0.544–0.750** maximum logit
shift under MTP versus **0.219** with MTP off. The DSPy writer spent **74.8%**
of its output tokens on `reasoning` in the instrumented Train batch. [Wave 3B](serving/experiments/WAVE3B.md)

| Val-13 concurrency | A5 active min / Closeness | A5 + opt-in A6 active min / Closeness | A6 speedup vs R0 |
| --- | ---: | ---: | ---: |
| C4/S4 | 26.74 / 0.57703 | **17.68 / 0.55299** | **5.86×** |
| C6/S6 | 21.30 / 0.51045 | **13.87 / 0.50627** | **7.47×** |

Each cell averages two Val repeats. `--a6-concise-writer` was evaluated on
Train and Val after Test sign-off. Speedups use the historical resumed R0
batch, and the A5 controls and A5+A6 batches ran in different waves. [Full Val-13 matrix](serving/experiments/WAVE3D.md)

### Results & Experimental Archive

| Resource | Contents |
| --- | --- |
| [Final results](docs/FINAL_RESULTS.md) | Hosted and Single-L4 results, figures, tables and source index |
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
├── scripts/                # run_baseline.sh, run_optimized.sh, run_config.sh, private-data hook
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
cd HPML-project
uv sync --locked                      # or: python -m venv .venv && pip install -r requirements.txt
sh scripts/install-hooks.sh           # pre-commit guard against private data
```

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

TODO(team): confirm the run time. With the server up as in 6.3, this reproduces the
optimized Val-13 row in Section 4 (about 30 active minutes on one L4):

```bash
export VLLM_BASE_URL=http://127.0.0.1:8000/v1 TAGS_FILE=... EXAMPLE_RUNS=...
bash scripts/run_optimized.sh
```

**Checkpoints:** not needed; weights are pulled from Hugging Face at the pinned revision.

---

## 7. Experiment Tracking

- **Dashboard:** TODO(team): public link
- **Platform:** Weights & Biases ([`profiling/wandb_log.py`](profiling/wandb_log.py) logs scores, timings, token counts and GPU samples, never scenario text or answers)
- **Run tags:** TODO(team): baseline runs tagged `baseline`, optimized runs `optimized`.
- **Report or saved view:** TODO(team)

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** TODO(team): baseline and optimized runs answer the
same 13 Val questions with the official scorer; state the tolerance and the result.

**Observations:** TODO(team), 3 to 6 bullets plus 1 or 2 figures from `results/figures/`.

**Known limitations to address:** the hosted-API harness numbers used thinking on while
the L4 runs used thinking off; several answer keys are under review with the mentor.

---

## 9. AI Use Disclosure

TODO(team): complete this table for the whole project; the same block goes in the report appendix.

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [ ] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude (Anthropic) | Repository restructuring for the HPML template: LICENSE, `requirements.txt` export, `configs/` and run scripts, README layout | `LICENSE`, `requirements.txt`, `configs/`, `scripts/run_*.sh`, `results/README.md`, `deliverables/README.md`, `README.md` structure | TODO(team) |
| TODO | TODO | TODO | TODO |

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
