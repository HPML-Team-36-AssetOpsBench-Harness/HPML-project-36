# HPML Project: AssetOpsBench

Columbia HPML (Fall 2026) team project with IBM Research. We use a structured
harness to improve Qwen 3.5 9B on AssetOpsBench counting questions, then serve
the same harness on one NVIDIA L4 to measure latency, throughput, cost per
question, and answer quality.

## From agent harness to L4 serving

Stirrup is the reference agent. The first harness labeled the work-order notes
again for each question. Label-once moved that work to preprocessing and
reuses Sonnet-generated MaintIE tags for 1,076 notes. For each question, Qwen
explores the tagged rows and writes Python counting code that the harness
executes in a restricted subprocess. Worked training examples, exact-format
sample rows, a class-string check, and tag-query helpers made that code more
reliable. We use the official AssetOpsBench scorer and report exact match
and mean Closeness, which gives partial credit for numeric answers.
[Harness evolution and results](docs/small-model-improvements-2026-11-18.md)

The serving benchmark runs the label-once pipeline with local, frozen inputs
and sends only its inference requests to vLLM through an IAP SSH tunnel.
Profiling the BF16 baseline showed that decode accounted for about 93% of
prefill-plus-decode time. We measured prefix caching and client concurrency,
then tested FP8 weights, MTP speculative decoding, scheduler limits, CUDA
Graphs, and FP8 attention KV cache. 

## Results

| Experiment | Observed result |
| --- | --- |
| Qwen 9B harness vs Qwen 9B Stirrup | Historical Closeness was **0.428 vs 0.227** across 13 validation and 19 test questions. The harness reused Sonnet tags. [Score table](docs/results-overview.md) |
| BF16 prefix caching and concurrency | In the eight-question pilot, median time to first token fell from **5.26 s to 1.66 s** with cold prefix caching. Going from one to four clients with prefix caching raised question throughput **2.95×** and lowered estimated compute per question **66%**. [Cache](serving/RESULTS.md#bf16-prefix-cache-at-one-client) · [Concurrency](serving/RESULTS.md#cold-bf16-prefix-concurrency) |
| Two MTP drafts vs one | Mean time per output token fell **12–14%** across three fixed 512-token replay pairs. Batch time fell about **9%** in two pairs and tied in one. [MTP results](serving/RESULTS.md#mtp-draft-length-at-four-clients) |
| Online FP8 vs BF16 weights | On ten new training questions, FP8 cut fixed-length batch time **34.3%** on average across three pairs. Full-harness Closeness fell from **0.625 to 0.474**. FP8 finished two scored batches faster and one slower. [Precision follow-up](https://github.com/HPML-Team-36-AssetOpsBench-Harness/HPML-project-36/blob/1209a55424c215a6b096d27227502d60f8e9a980/serving/RESULTS.md#ten-question-bf16-versus-fp8-follow-up) |
| Scheduler budget and CUDA Graphs | In separate fixed-length replay pairs, increasing the token budget from 2,048 to 4,096 took **17% longer** and disabling CUDA Graphs took **22% longer**. [Scheduler](serving/RESULTS.md#scheduler-token-budget-at-four-clients) · [CUDA Graphs](serving/RESULTS.md#decode-bottleneck-on-fp8--mtp) |
| BF16 weights with FP8 KV cache and MTP | With Triton for target and draft attention, the preset served the full **65,536-token** context. The scored pilot took **4.3×** as long as FP8 weights with unquantized KV. The pair changed both precisions. [FP8 KV result](serving/RESULTS.md#bf16-weights-with-fp8-attention-kv-cache) |
| Final study: optimized vs unoptimized server | On ten training questions, FP8 + prefix cache + two-draft MTP at four clients was **6.0×** faster than BF16 at one client on the fixed-length replay and **7.7×** faster end to end over three repeats (range 6.7–9.8×). Closeness was **0.641 vs 0.653** (p = 0.93), which differs from the FP8 row above on a different cohort. [Final study](serving/FINAL.md) |
| BF16 prefix caching on validation | On 13 questions at four clients, Closeness went from **0.601 to 0.583**, with **1/13** exact in both arms. The cached batch took **61 min vs 22 min**, and vLLM counted roughly three times as many output tokens. [Validation result](serving/RESULTS.md#paired-validation) |

The historical harness score uses hosted Qwen with thinking enabled. The L4
experiments above use thinking off. The ten-question L4 thinking-on run is
still incomplete. The [serving report](serving/RESULTS.md) has the full metric
tables, including estimated compute cost, queue time, and peak GPU memory.

## Reproduce the baselines

From the repository root, run `uv sync --locked`. Set `SCENARIO_DATA_DIR`,
`ASSETOPSBENCH_DIR`, and `HARNESS_OUT_DIR` in the ignored `.env` using
[the template](.env.example). Start the AssetOpsBench fork's CouchDB with
`docker compose -f src/couchdb/docker-compose.yaml up -d` from that checkout.
Use the archived tags, train-only worked examples, data snapshot, and scorer
for the experiment you want to reproduce.

### Qwen 9B harness quality on validation

```bash
LM_REASONING=default uv run --locked python -m harness.run \
  --split val --program label_once --task-model tokenrouter/qwen/qwen3.5-9b \
  --tags-file "$QUALITY_TAGS_FILE" --examples-run "$QUALITY_EXAMPLE_RUNS" \
  --explore-rounds 2 --review-rounds 0 --repeats 2 --threads 3 \
  --scheme-examples --tag-check --robust-code --worked-examples 3 \
  --exact-samples --literal-check --helpers \
  --reasoning default --temperature 1 --max-tokens 32000 --name qwen9b-harness-val
```

### Single-L4 BF16 serving baseline

Use the pinned server environment and bring up the `base` preset on an
approved L4. Follow the ,
then restart the server after the generation smoke check. Set shell variables
`SERVING_TAGS_FILE` to the frozen serving tags and `SERVING_EXAMPLE_RUNS` to
the serving pilot's comma-separated list of training run directories under
`HARNESS_OUT_DIR`. The wrapper runs the eight pilot training questions at one
client, with prefix caching disabled, thinking off, and temperature 0.

```bash
export VLLM_BASE_URL=http://127.0.0.1:8000/v1
uv run --locked python -m profiling.serving_bench run \
  --stage train --backend vllm --preset base --cache-state disabled --threads 1 \
  --tags-file "$SERVING_TAGS_FILE" --examples-run "$SERVING_EXAMPLE_RUNS" \
  --name l4-bf16-base-train-c1
```

Scores, timings, and serving metrics are saved under `HARNESS_OUT_DIR`. Use the
 to capture GPU logs, reproduce
the paired runs, and stop the dedicated VM when finished. The commands above
use validation and training only. Test evaluation stays reserved for the
[final evaluation procedure](evaluation/run_final.py).

### Final serving study

Final report: [docs/final-report/final_report.tex](docs/final-report/final_report.tex). Create or start the VM and install the pinned stack (vLLM 0.22.0, PyTorch 2.11, CUDA 12.9) as in  and . For each row below, start a fresh server on the VM with `source ~/vm/benchmark.env && [SPEC_TOKENS=2] bash ~/vm/serve.sh <preset>`, keep the SSH tunnel to port 8000 open, then run from your machine:

```bash
inputs=(--tags-file <tags json> --examples-run <worked-example runs> --train-ids 8,21,22,23,26,28,37,38,40,50)
# Fixed-length replay (512 output tokens per request): serving speed only.
uv run python -m profiling.serving_replay "${inputs[@]}" --preset base --concurrency 1
# Full harness: end-to-end time and accuracy. --max-tokens 8000 caps each call (see serving/FINAL.md).
full=(uv run python -m profiling.serving_bench run "${inputs[@]}" --stage train --backend vllm --max-tokens 8000)
"${full[@]}" --preset base    --cache-state disabled --threads 1 --name fr-A-base-c1-r1     # A: unoptimized, once
"${full[@]}" --preset fp8-mtp --cache-state cold     --threads 4 --name fr-B-fp8mtp2-c4-r1  # B: SPEC_TOKENS=2 on the server
"${full[@]}" --preset prefix  --cache-state cold     --threads 4 --name fr-C-prefix-c4-r1   # C: BF16 + prefix cache
export VLLM_REPETITION_STOP=8-512:6                                                         # D and E: stop looping replies
"${full[@]}" --preset fp8-mtp --cache-state cold     --threads 4 --name fr-D-repstop-c4-r1  # D
"${full[@]}" --preset fp8-mtp --cache-state cold     --threads 8 --name fr-E-repstop-c8-r1  # E
# Tables for serving/FINAL.md and one CSV row per run (arms B to E: repeats r1, r2, r3).
uv run python -m profiling.final_summary --csv serving/final-metrics.csv
```

Replay presets in order: `base` (1 and 4 clients), `prefix`, `fp8`, `fp8-mtp` with `SPEC_TOKENS=2` (4 and 8 clients). Results and their interpretation: [serving/FINAL.md](serving/FINAL.md).

**Tracking.** `uv run --with wandb python -m profiling.wandb_sync` publishes every run to the W&B project [`HPML_DHVAL_PROJECT`](https://forge.coreweave.com/wandb/zk2325-columbia-university/HPML_DHVAL_PROJECT) with its hardware and configuration; it needs `WANDB_API_KEY`, `WANDB_ENTITY` and `WANDB_PROJECT` in `.env`.

### Tests

```bash
uv run --with pytest pytest -q
```

## References

The [project docs folder on Google Drive](https://drive.google.com/drive/u/1/folders/1c4cUCWx95JF3zMCbSTAhLh00JtQ0nHYU) contains the project proposal, instructions, plans, progress updates, and other project documents.

- [Scenario data repository](https://github.com/HPML-Team-36-AssetOpsBench-Harness/scenarios_data)

## Repos

- Our AssetOpsBench fork: https://github.com/HPML-Team-36-AssetOpsBench-Harness/AssetOpsBench
- Upstream: https://github.com/IBM/AssetOpsBench

## Layout

| Folder | Contents |
| --- | --- |
| `common/` | Shared API and vLLM model adapters and per-phase timing and token meters |
| `fsiq/` | FailureSensorIQ baseline + GEPA reproduction |
| `harness/` | Label-and-count harness (DSPy): read the question, label every work-order note, count with generated code |
| `knowledge/` | Public MaintIE category list given to the harness as fixed reference text |
| `evaluation/` | Scenario loading, official scorer bridge, strict / closeness / within-1 scores, baseline re-scoring |
| `optimize/` | Exploratory GEPA and harness experiments |
| `profiling/` | Serving benchmark runner, fixed-length replay, final-study tables (`final_summary.py`), W&B publishing (`wandb_sync.py`), and profiler analysis |
| `serving/` | Our own vLLM server for Qwen 3.5 9B on a GCP L4 VM: VM scripts, experiment presets, step-by-step |
| `splits/` | `splits.json`: scenario IDs only |
| `docs/` | Harness results, design notes, failure cases, and the exposure log |

## Private data rules

Keep private inputs, ground truth, and trajectories outside the repository and outside AI coding tools. Log access in [the exposure log](docs/exposure-log.md). Install the repository's pre-commit hook before contributing.

## Earlier experiments

The [early results](docs/results-2026-11-13.md)
cover per-question tagging, label-once, and GEPA. The final harness uses two
exploration rounds and zero review rounds. The [follow-up ablations](docs/results-2026-11-15-step3.md)
document the decision to turn off answer review.

<details>
<summary>Legacy FailureSensorIQ and Stirrup commands</summary>

### FailureSensorIQ data

```powershell
uv run python -m fsiq.data
```

### FailureSensorIQ baseline and GEPA

```powershell
$env:PYTHONUTF8=1
uv run python -m fsiq.run_gepa --task-model ollama_chat/granite4:micro --reflection-model tokenrouter/openai/gpt-5.4-mini --budget light
```

macOS / Linux:

```bash
export PYTHONUTF8=1
uv run python -m fsiq.run_gepa --task-model ollama_chat/granite4:micro --reflection-model tokenrouter/openai/gpt-5.4-mini --budget light
```

### Run the original Stirrup agent

```powershell
cd AssetOpsBench
$env:PYTHONUTF8=1
docker compose -f src/couchdb/docker-compose.yaml up -d
uv run plan-execute --show-plan --show-trajectory --model-id tokenrouter/openai/gpt-5.4-mini "What sensors are on Chiller 6?"
```

macOS / Linux:

```bash
cd AssetOpsBench
export PYTHONUTF8=1
docker compose -f src/couchdb/docker-compose.yaml up -d
uv run plan-execute --show-plan --show-trajectory --model-id tokenrouter/openai/gpt-5.4-mini "What sensors are on Chiller 6?"
```

Needs a `.env` in AssetOpsBench with the TokenRouter and CouchDB settings (template: `.env.public`). Never commit `.env`.

</details>
