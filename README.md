# HPML Project: AssetOpsBench

Columbia HPML (Fall 2026) team project with IBM Research. We study AssetOpsBench agent failures and whether an auditable harness and prompt optimization (GEPA) can improve accuracy. The recorded midpoint reference baseline uses the original code-enabled Stirrup agent.

## Midpoint experiments (November 14–15, 2026)

[Experiment index](docs/experiments/2026-11-midpoint/README.md) · [Chinese midpoint report](docs/experiments/2026-11-midpoint/midpoint-report.zh.md) · [Qwen GPU notebook](profiling/qwen/HPML_Qwen_GPU_Profiling.ipynb)

The original 600-second API baseline returned 47/64 answers (upstream `static_json`: 5/64). A separate 1800-second recovery returned all 17 missing answers. The combined collection has 64/64 answers, with 6/64 upstream passes and 5/64 stripped-text matches. It is not a fresh single-pass evaluation or a GEPA improvement. The T4/Qwen2.5-3B component experiment completed 18 configurations / 90 measurements; its performance results are separate from API-agent accuracy. These Qwen baseline/profiling runs do not include GEPA; teammate H1/H2 results are recorded separately in [docs/results-2026-11-13.md](docs/results-2026-11-13.md).

[Qwen H1/GEPA integration results](docs/experiments/2026-11-h1-gepa/README.md): H1 completed13/13 validation scenarios with1 official pass; the one-proposal GEPA pilot retained the seed and showed no optimization gain.

See the .

## References

The [project docs folder on Google Drive](https://drive.google.com/drive/u/1/folders/1c4cUCWx95JF3zMCbSTAhLh00JtQ0nHYU) contains the project proposal, instructions, plans, progress updates, and other project documents.

- [Scenario data repository](https://github.com/HPML-Team-36-AssetOpsBench-Harness/scenarios_data)

## Repos

- Our AssetOpsBench fork: https://github.com/HPML-Team-36-AssetOpsBench-Harness/AssetOpsBench
- Upstream: https://github.com/IBM/AssetOpsBench

## Layout

| Folder | Contents |
| --- | --- |
| `common/` | `make_lm` (cache off, TokenRouter routing) and `Meter` (time and tokens per phase), shared by all experiments |
| `fsiq/` | FailureSensorIQ baseline + GEPA reproduction |
| `harness/` | Label-and-count harness (DSPy): read the question, label every work-order note, count with generated code |
| `knowledge/` | Public MaintIE category list given to the harness as fixed reference text |
| `evaluation/` | Scenario loading, official scorer bridge, strict / closeness / within-1 scores, baseline re-scoring |
| `optimize/` | GEPA on the harness (H2), with a bounded Qwen integration pilot |
| `profiling/` | HPML profiling and serving optimizations |
| `splits/` | `splits.json`: scenario IDs only |
| `docs/` | Exposure log, failure cases |

## Private data rules

Keep private inputs, ground truth, and trajectories outside the repository and outside AI coding tools. Log access in [the exposure log](docs/exposure-log.md). Install the repository's pre-commit hook before contributing.

## Tests

```bash
uv run --with pytest pytest -q --ignore=scripts/experiments
```

The frozen experiment-tooling tests need optional analysis dependencies; run them separately as documented in [scripts/experiments/README.md](scripts/experiments/README.md). The core suite above includes the offline artifact-verifier mutation checks.

## Label-and-count harness

Needs `.env` with the paths in `.env.example`, Docker running, and CouchDB started in the AssetOpsBench fork (`docker compose -f src/couchdb/docker-compose.yaml up -d`).

```bash
export PYTHONUTF8=1
uv run python -m evaluation.rescore_baseline          # baseline scores from the mentor's stirrup runs, no reruns
uv run python -m harness.run --split train --ids 51,10 \
    --task-model tokenrouter/anthropic/claude-opus-5 --baseline-model claude-opus-5 --name pilot
```

Two designs:

- `--program per_question` (`harness/program.py`): per question, write label fields + guide, label all 1,076 notes, count with code. About $2 per scenario with Opus 5.
- `--program label_once` (`harness/tagging.py`, `harness/label_once.py`):
  - **Tagging.** Every note is tagged once, MaintIE style, using the public scheme and annotation guidelines in `knowledge/`. It produces entities (nested allowed) and relations. About $10 with Opus 5. The result is cached, and a run that stops resumes where it left off.
  - **Counting.** For each question, one call writes counting code over the tags. About $0.17 per scenario.
  - **Self-checks:**
    - Always on: a term report showing how the tags treat each word of the question (this surfaces conflicts like "the question calls *unserviceable* wear, but it is tagged as a failed state"), and a format check.
    - `--explore-rounds N`: the model looks at the data before writing the code.
    - `--review-rounds N`: after the first answer, the model checks its own answer and repairs it, by fixing specific notes' tags and/or rewriting the code.

```bash
uv run python -m harness.tagging --scenario 51 --model anthropic/claude-opus-5     # once
uv run python -m harness.run --program label_once --split val --repeats 2 --review-rounds 1 \
    --task-model anthropic/claude-opus-5 --baseline-model claude-opus-5 --name lo_review --max-tokens 32000
uv run python -m optimize.run_gepa --train-ids 51,10,31,36,1,44,54 \
    --task-model anthropic/claude-opus-5 --reflection-model anthropic/claude-opus-5-5 \
    --max-metric-calls 70 --name gepa                                               # H2
```

`anthropic/<model>` calls the Claude API with `ANTHROPIC_API_KEY`; `tokenrouter/<model>` uses the shared TokenRouter key.

- Scores: `strict` (official pass flag), `closeness` (per number, smaller / larger, averaged), `within_1`. Defined in `evaluation/score.py`.
- `splits/splits.json` is frozen (32 train / 13 val / 19 test). Test scenarios can only be loaded by the final evaluation.
- Outputs go to `HARNESS_OUT_DIR/<name>/`, outside the repo.

## FailureSensorIQ data

```powershell
uv run python -m fsiq.data
```

## Baseline + GEPA

```powershell
$env:PYTHONUTF8=1
uv run python -m fsiq.run_gepa --task-model ollama_chat/granite4:micro --reflection-model tokenrouter/openai/gpt-5.4-mini --budget light
```

macOS / Linux:

```bash
export PYTHONUTF8=1
uv run python -m fsiq.run_gepa --task-model ollama_chat/granite4:micro --reflection-model tokenrouter/openai/gpt-5.4-mini --budget light
```

## Run the agent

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
