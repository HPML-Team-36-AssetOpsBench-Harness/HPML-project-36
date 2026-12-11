# Results

Public, aggregate results only. Per-question records, predictions, model replies and
scenario text stay in the private run store and are never committed.

| What | Where |
| --- | --- |
| Serving tables (replay, Train ablation, Val, Test sign-off) | [serving/RESULTS.md](../serving/RESULTS.md) |
| Every run with its configuration and metrics | [serving/experiments/LEDGER.csv](../serving/experiments/LEDGER.csv) |
| Per-run metric exports | `serving/*-metrics.csv` |
| Harness quality across agents | [docs/results-overview.md](../docs/results-overview.md) |

Figures for the report and presentation are built into [`docs/figures/`](../docs/figures/) by `uv run --no-project --script docs/figures/build_plots.py`; Overleaf tables are in [`docs/tables/tables.tex`](../docs/tables/tables.tex).
