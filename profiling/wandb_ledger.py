"""Backfill serving/experiments/LEDGER.csv into Weights & Biases, one W&B run per ledger row.

    uv run --locked --with wandb python -m profiling.wandb_ledger --dry-run
    uv run --locked --with wandb python -m profiling.wandb_ledger            # needs `wandb login`

Each run carries the configuration the course asks for (GPU, dtype, context, sequence slots,
clients, warm-up, split, provisioning) and every numeric ledger column as summary metrics.
Tags mark `baseline`, `optimized` and `ablation` runs for side-by-side views. When
HARNESS_OUT_DIR/<run_id>/gpu.csv exists (serving/vm/gpu_log.sh), the samples inside that run's
batch window are logged as GPU utilization, memory and power curves. Only aggregate scores,
timings, token counts and GPU samples leave the machine.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER = REPO_ROOT / "serving/experiments/LEDGER.csv"
CONFIG_COLUMNS = (
    "run_id", "timestamp", "git_sha", "track", "step_name", "layer", "change_summary", "harness_flags",
    "serving_preset", "concurrency", "prefix_cache", "mtp_steps", "split", "n_items", "max_model_len",
    "max_num_seqs", "cuda_graphs", "vm_machine_type", "provisioning_model", "vm_zone", "hourly_vm_usd",
    "resumed", "verdict", "paired_w_t_l", "exact_match", "finish_reasons", "error_breakdown",
    "a5_compaction_count",
)
GROUPS = ("phase1b", "phase2a", "phase2b", "phase3", "wave2b", "wave2c", "wave3b", "wave3c", "wave3d",
          "l4-signoff", "remeasure", "a6abba", "fp8abba", "testbase")


def flags(row: dict) -> list[str]:
    try:
        return json.loads(row.get("harness_flags") or "[]")
    except json.JSONDecodeError:
        return []


def role(row: dict) -> str:
    """baseline / optimized / ablation, from the recorded configuration rather than the run name."""
    f = flags(row)
    if row["track"] == "2" and f and "--a3-context-cap" not in f and "--max-tokens" in f \
            and f[f.index("--max-tokens") + 1] == "32000":
        return "baseline"
    if row["track"] == "1" and row["serving_preset"] == "base" and row["concurrency"] == "1":
        return "baseline"
    if ("--a5-phase-caps" in f and "--a6-concise-writer" not in f and row["concurrency"] == "4"
            and "fp8" not in row["serving_preset"]
            and row["split"] in ("val", "test") and row["max_model_len"] in ("", "32768")):
        return "optimized"
    return "ablation"


def number(value: str):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return int(x) if x.is_integer() and "." not in str(value) else x


def describe(row: dict) -> tuple[dict, dict, list[str], str]:
    group = next((g for g in GROUPS if row["run_id"].startswith(g)), "other")
    preset = row["serving_preset"]
    config = {k: row.get(k, "") for k in CONFIG_COLUMNS}
    config |= {
        "gpu": "1x NVIDIA L4 24GB",
        "weights_dtype": "fp8" if "fp8" in preset else "bf16",
        "kv_cache_dtype": "fp8" if preset == "mtp-fp8-kv" else "auto",
        "warm_compile_cache": "warm" in row["run_id"] or group not in ("phase1b", "phase2a", "phase3"),
        "role": role(row),
    }
    metrics = {k: x for k, v in row.items() if k not in CONFIG_COLUMNS and (x := number(v)) is not None}
    tags = [config["role"], group, f"track-{row['track']}", f"split-{row['split'] or 'none'}",
            f"preset-{preset or 'none'}", f"c{row['concurrency'] or '?'}"]
    if "interrupted" in row["step_name"] or row.get("resumed") == "True":
        tags.append("interrupted-or-resumed")
    return config, metrics, tags, group


def batch_window(run_dir: Path) -> tuple[float, float] | None:
    latest = run_dir / "latest_session.json"
    if latest.is_file():
        timing = run_dir / json.loads(latest.read_text(encoding="utf-8"))["name"] / "batch_timing.json"
    else:
        timing = run_dir / "batch_timing.json"  # evaluation.run_final writes it in the run directory
    if not timing.is_file():
        return None
    t = json.loads(timing.read_text(encoding="utf-8"))
    return t["started_at"], t["ended_at"]


def gpu_series(path: Path, window: tuple[float, float] | None) -> list[dict]:
    """nvidia-smi samples as W&B points, keeping only the batch window when one is known."""
    rows = list(csv.reader(path.open(encoding="utf-8")))
    head = [h.strip().split(" [")[0] for h in rows[0]]
    out = []
    for r in rows[1:]:
        stamp = datetime.strptime(r[0].strip()[:23], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
        if window and not window[0] <= stamp <= window[1]:
            continue
        point = {"gpu/t_s": stamp - (window[0] if window else 0)}
        for h, v in zip(head[1:], r[1:]):
            if (x := number(v.strip().split(" ")[0])) is not None:  # "24 %" when nvidia-smi kept units
                point[f"gpu/{h}"] = x
        out.append(point)
    if out and not window:
        start = out[0]["gpu/t_s"]
        for point in out:
            point["gpu/t_s"] -= start
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ledger", type=Path, default=LEDGER)
    p.add_argument("--only", help="comma-separated run_id prefixes to upload")
    p.add_argument("--dry-run", action="store_true", help="print what would be logged")
    args = p.parse_args()

    rows = list(csv.DictReader(args.ledger.open(encoding="utf-8")))
    if args.only:
        rows = [r for r in rows if r["run_id"].startswith(tuple(args.only.split(",")))]
    out = Path(os.environ["HARNESS_OUT_DIR"]).expanduser() if os.environ.get("HARNESS_OUT_DIR") else None
    if not args.dry_run:
        import wandb  # optional dependency: uv run --with wandb
    for row in rows:
        config, metrics, tags, group = describe(row)
        gpu = out / row["run_id"] / "gpu.csv" if out else None
        series = gpu_series(gpu, batch_window(gpu.parent)) if gpu and gpu.is_file() else []
        if args.dry_run:
            print(f"{row['run_id']}: {config['role']} group={group} metrics={len(metrics)} gpu_samples={len(series)}")
            continue
        run = wandb.init(name=row["run_id"], id=row["run_id"][:64], resume="allow", group=group,
                         tags=tags, config=config, job_type="ledger", reinit="finish_previous")
        if series:
            run.define_metric("gpu/t_s")
            run.define_metric("gpu/*", step_metric="gpu/t_s")
            for point in series:
                run.log(point)
        run.summary.update(metrics)
        run.finish()


if __name__ == "__main__":
    main()
