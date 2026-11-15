# Recorded midpoint experiment tooling

These Python files are byte-for-byte copies of the orchestration, auditing, analysis and synthetic tests used for the November14–15 experiments. The original agent repository was not modified. In particular, the hash of `run_api_baseline.py` remains the historical runner hash recorded in the original configuration.

## Safe offline checks

From the repository root:

```bash
uv run --no-project --with requests --with python-dotenv --with pandas --with numpy --with matplotlib python -m unittest discover -s scripts/experiments -p 'test_*.py'
python3 scripts/verify_midpoint_artifacts.py
```

The15 synthetic tests cover timeout handling, score ownership, environment auditing and outcome-independent selection. They do not call a model, Docker or proprietary files.

## Reusing the baseline entry point

`run_api_baseline.py` accepts explicit `--repo`, `--data`, `--output`, `--model`, `--workers`, `--port`, and `--timeout` arguments. It needs an independently prepared clean AssetOpsBench checkout and its `.venv`, Docker images, externally configured credentials, and authorized external data. Output must remain outside this repository because it contains private answers and trajectories. Running it incurs API usage; importing it or running the offline tests does not.

The recovery wrappers are historical records, **not portable entry points in this copied layout**. In particular `run_completion_recovery.py` derives paths from its original workspace layout and expects the unmodified original selection/configuration and private local evidence. Its original17-ID cohort and1800s/30-turn protocol are documented in the reports. Do not point it at the path-normalized exported summaries. A future rerun should use explicit paths in a separately versioned controller, preserving these files.

## GPU analysis

`analyze_qwen_profiling.py` reads the small GPU result files, the executed notebook and the source notebook one directory above the result folder. The exported layout preserves that relationship. It regenerates descriptive tables, figures, and analysis files in the directory supplied on its command line, so use a disposable copy when verifying the frozen bundle. Large raw CUDA traces and their ZIP are retained externally; compact operator tables and the trace summary are included here.

No source questions, ground truth, maintenance records, raw agent outputs or credentials are included in this tooling directory. Existing references to those file types in code are runtime paths, not embedded input data.
