# HPML Project: AssetOpsBench

Columbia HPML (Fall 2026) team project with IBM Research. We study where the AssetOpsBench plan-execute agent fails and whether prompt optimization (GEPA) can fix it.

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
| `harness/` | H1 harness: interpret, record-level decisions, deterministic aggregation, verification |
| `evaluation/` | Scenario loading and scoring (strict exact match is primary; tolerant reported separately) |
| `optimize/` | GEPA on the harness (H2), pending Dr. Patel's code |
| `profiling/` | HPML profiling and serving optimizations |
| `splits/` | `splits.json`: scenario IDs only |
| `docs/` | Exposure log, failure cases |

## Private data rules

Keep private inputs, ground truth, and trajectories outside the repository and outside AI coding tools. Log access in [the exposure log](docs/exposure-log.md). Install the repository's pre-commit hook before contributing.

## Tests

```bash
uv run --with pytest pytest -q
```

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
