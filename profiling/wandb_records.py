"""Upload runs that have no LEDGER.csv row (API, local CPU, Insomnia, replays) to W&B.

    uv run --locked --with wandb python -m profiling.wandb_records --dry-run
    uv run --locked --with wandb python -m profiling.wandb_records          # needs `wandb login`

Each record in profiling/wandb_records.json becomes one W&B run with its config and summary.
An optional "gpu_csv" path, relative to HARNESS_OUT_DIR, adds GPU curves as in wandb_ledger.
Only aggregate numbers leave the machine.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from profiling.wandb_ledger import gpu_series

RECORDS = Path(__file__).with_name("wandb_records.json")


def load(path: Path) -> list[dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    ids = [r["run_id"] for r in records]
    assert len(ids) == len(set(ids)) and all(len(i) <= 64 for i in ids), "run_id must be unique and <= 64 chars"
    return records


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--records", type=Path, default=RECORDS)
    p.add_argument("--only", help="comma-separated run_id prefixes to upload")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    records = load(args.records)
    if args.only:
        records = [r for r in records if r["run_id"].startswith(tuple(args.only.split(",")))]
    out = Path(os.environ.get("HARNESS_OUT_DIR", ".")).expanduser()
    if not args.dry_run:
        import wandb  # optional dependency: uv run --with wandb
    for r in records:
        gpu = out / r["gpu_csv"] if r.get("gpu_csv") else None
        series = gpu_series(gpu, tuple(r["window"]) if r.get("window") else None) if gpu and gpu.is_file() else []
        if args.dry_run:
            print(f"{r['run_id']}: group={r['group']} tags={r['tags']} metrics={len(r['summary'])} gpu_samples={len(series)}")
            continue
        run = wandb.init(name=r["run_id"], id=r["run_id"], resume="allow", group=r["group"], tags=r["tags"],
                         config=r["config"] | {"role": r["tags"][0]}, job_type="record", reinit="finish_previous")
        if series:
            run.define_metric("gpu/t_s")
            run.define_metric("gpu/*", step_metric="gpu/t_s")
            for point in series:
                run.log(point)
        run.summary.update(r["summary"])
        run.finish()


if __name__ == "__main__":
    main()
