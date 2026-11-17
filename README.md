# HPML Project: AssetOpsBench

Columbia HPML (Fall 2026) team project with IBM Research. We study AssetOpsBench agent failures and whether an auditable harness and prompt optimization (GEPA) can improve accuracy. The recorded midpoint reference baseline uses the original code-enabled Stirrup agent.

## Midpoint experiments (November 14–15, 2026)

[Experiment index](docs/experiments/2026-11-midpoint/README.md) · [Chinese midpoint report](docs/experiments/2026-11-midpoint/midpoint-report.zh.md) · [Qwen GPU notebook](profiling/qwen/HPML_Qwen_GPU_Profiling.ipynb)

The original 600-second API baseline returned 47/64 answers (upstream `static_json`: 5/64). A separate 1800-second recovery returned all 17 missing answers. The combined collection has 64/64 answers, with 6/64 upstream passes and 5/64 stripped-text matches. It is not a fresh single-pass evaluation or a GEPA improvement. The T4/Qwen2.5-3B component experiment completed 18 configurations / 90 measurements; its performance results are separate from API-agent accuracy. GEPA has not been run for these AssetOpsBench experiments.

## Current Stirrup + GEPA integration

[PR6](https://github.com/HPML-Team-36-AssetOpsBench-Harness/HPML-project-36/pull/6)
consolidates the scoring/split work from PR4, offline Stirrup integration from
PR5, bounded pilot runner and Qwen API/budget configuration. Its base is the
PR2 evidence branch. See the [offline review](docs/experiments/qwen-adapter-offline-review.md).
Qwen adaptation has passed synthetic tests only; real TokenRouter compatibility
and prices remain unverified. PR consolidation runs no models or test19 and
does not authorize merging or a paid smoke.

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
| `fsiq/` | Legacy FailureSensorIQ experiments; outside the current Stirrup scope |
| `harness/` | Legacy label-once H1 implementation; not the current mainline |
| `evaluation/` | Scenario loading and the upstream scorer bridge; closeness and within-1 are auxiliary |
| `optimize/` | Stirrup prompt injection, bound rollout and GEPA adapter; legacy H2 scripts retained |
| `experiments/` | Bounded Stirrup/GEPA runner, explicit API/pricing configuration and synthetic tests |
| `profiling/` | HPML profiling and serving optimizations |
| `splits/` | `splits.json`: scenario IDs only |
| `docs/` | Exposure log, failure cases |

## Private data rules

Keep private inputs, ground truth, and trajectories outside the repository and outside AI coding tools. Log access in [the exposure log](docs/exposure-log.md). Install the repository's pre-commit hook before contributing.

## Tests

```bash
uv run --with pytest pytest -q --ignore=scripts/experiments
```

To run the synthetic upstream scorer integration test, set `ASSETOPSBENCH_TEST_DIR`
to the AssetOpsBench checkout before running the suite. Without it, that test is skipped.
`evaluation.aob_scorer.official_scores` blocks test metadata by default; a final
evaluation caller can explicitly pass `allow_test=True` with scenario IDs after
freezing the method. This flag is a caller-controlled guard, not proof of method
freeze. Scenario IDs are required for all scoring; a missing scenario directory or
an unsupported or model-based scorer causes an error. The bridge reuses upstream
answer cleaning and dispatch for `static_json`, `fcc`, and `fmea`. No final-evaluation runner is
included yet.

The frozen experiment-tooling tests need optional analysis dependencies; run them separately as documented in [scripts/experiments/README.md](scripts/experiments/README.md). The core suite above includes the offline artifact-verifier mutation checks.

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
