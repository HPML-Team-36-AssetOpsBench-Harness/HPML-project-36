# Counting performance experiment

Base branch: `harness-label-count` at `b7e3837`. The [team plan](https://docs.google.com/document/d/1Ir6VaqJVZzohHQycc_mux8zrANZsuCIdYoms67okOUs/edit) calls for paired comparisons, held-out scenario families, and a measured cost and latency study. The [mentor notes](https://drive.google.com/file/d/1etTgpMxP6zA2mEx8abA9g02rMTe5N3aJ/view) fix the source questions, ground truth, and data. [The course assignment](https://drive.google.com/file/d/1Nuxfp25ejemzEjACwpZZaIeeJLbNGmIL/view) calls for a reproducible before-and-after performance claim. The branch README identifies Stirrup as the reference agent. The experiments here compare changes within the label-once harness.

## Methods

- Baseline: the label-once code writer with two exploration rounds, exact rows, helper functions, literal checks, and parsing retries.
- Remove or reduce exploration. Check the trade-off in correctness as well as the number of model calls.
- Select half the displayed example rows by question-word overlap. Select the rest across the snapshot to keep examples of the data layout.
- Ask DSPy for code directly, without a separate visible reasoning field.
- Ask for a structured plan for simple work-order counts. Python derives each total from the unique work-order IDs for that group. If the plan fails schema or format checks, the harness uses the original code path. The plan currently supports conjunctions of exact raw-field and tag-class filters with optional alternatives within a field.

Record official strict exact match, branch closeness, answer wall time, model calls, and both token counts. Measure one-time tagging separately. Synthetic prompts use generated records and tags. Real scenarios use the same frozen splits, model, tag snapshot, and official scorer in every configuration. Raw run outputs stay outside the repository.

## Reproduce the synthetic comparison

Set `TOKENROUTER_BASE_URL`, `TOKENROUTER_API_KEY`, and `ASSETOPSBENCH_DIR` in the ignored `.env`. Use a writable output path outside this repository. The runner uses the official scorer from the fork and accepts `ASSETOPSBENCH_PYTHON` to select an existing compatible Python environment.

```powershell
$env:LM_REASONING = 'off'
uv run python -m scripts.benchmark_counting --model tokenrouter/qwen/qwen3.5-9b --settings reference no-explore focused direct --cases 4 --output (Join-Path $env:HARNESS_OUT_DIR 'screen.jsonl')
uv run python -m scripts.benchmark_counting --model tokenrouter/qwen/qwen3.5-9b --settings reference structured --seed 7331 --first-case 5 --cases 4 --output (Join-Path $env:HARNESS_OUT_DIR 'confirm.jsonl')
```

## Synthetic screening results

Qwen 3.5 9B through TokenRouter. Reasoning off, temperature 0.3, maximum 4,096 tokens, one run per setting on each of four generated questions. The runner shuffles the setting order for each question. Wall time covers the answer pipeline and excludes the official scoring subprocess.

| Setting | Strict | Closeness | Mean seconds | Calls per question | Mean input tokens | Mean output tokens |
|---|---:|---:|---:|---:|---:|---:|
| Two exploration rounds | 4/4 | 1.000 | 20.55 | 3.00 | 33,456 | 1,571 |
| Zero exploration rounds | 3/4 | 0.750 | 12.39 | 1.00 | 12,696 | 1,250 |
| Zero exploration and focused sample rows | 3/4 | 0.750 | 36.92 | 2.00 | 24,858 | 4,036 |
| Zero exploration and direct code | 3/4 | 0.813 | 7.48 | 1.25 | 15,848 | 212 |

Direct code was 2.75 times faster than two exploration rounds and missed one answer. Focused samples did not recover strict accuracy on these questions. One run reached the generation cap on multiple calls, which drove up its mean latency. This screen includes four questions and one trial per setting. It identifies trade-offs for the next comparison.

The initial launch on DSPy 3.5 failed before model calls because its adapter returns a Prompt object. DSPy 3.4.1 reproduced the branch's adapter contract. Initial structured-plan attempts produced prose or failed parsing and fell back to the code writer. The current version uses DSPy's JSON adapter and sends only the data description and term report to the planner.

## Local aggregation results

Run `uv run python -m scripts.benchmark_counting --kernel` to replay the CPU comparison. It builds 1,076 synthetic rows, counts failed work orders in two groups, and asserts equality of the answers and evidence IDs. It alternates the order of the two methods, discards two warm-up pairs, and times 30 pairs.

| Path | Median | P95 |
|---|---:|---:|
| Existing aggregation subprocess | 114.673 ms | 142.869 ms |
| In-process count plan | 3.592 ms | 5.106 ms |

This is a 31.9× median speedup for the local aggregation stage on Windows with Python 3.12.9. The timer includes child process startup and row serialization in the baseline. It excludes all model calls, prompt construction, tagging, and scoring.

The same timing protocol reproduced the effect on the real 1,076-row work-order snapshot. Run `uv run python -m scripts.benchmark_counting --kernel-scenario 51` with the local read-only record source configured. The probe groups by the two most frequent asset numbers. It checks equality of both answers and every selected ID before timing and prints only timing and workload metadata.

| Path | Median | P95 |
|---|---:|---:|
| Existing aggregation subprocess | 118.763 ms | 152.490 ms |
| In-process count plan | 2.432 ms | 4.574 ms |

The 48.8× median reduction applies to this two-group CPU workload. An initial replay measured 40.8×. The probe uses a fixed plan and does not evaluate the model's ability to infer it.

## Reproduce a benchmark comparison

The MCP-backed loader is the default. A local read-only run can set `HARNESS_RECORD_SOURCE=manifest` and `ASSETOPSBENCH_PYTHON`. This uses the AssetOpsBench manifest resolution, normalization, work-order listing, and response schema without resetting a CouchDB instance. Compare both variants with the same record source and cached tags. Setting `HARNESS_OUT_DIR` keeps the cache and run results outside the repository.

For each experiment keep the existing `--program label_once` flags constant and vary `--explore-rounds`, `--focused-samples`, `--direct-code`, or `--structured-count`. Use `--split val` for the paired comparison, with unique `--name` values and the same pinned `--tags-file`.
