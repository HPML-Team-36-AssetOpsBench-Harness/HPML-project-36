"""Log a finished harness run (and its vLLM server metrics) to Weights & Biases.

    uv run --with wandb python -m profiling.wandb_log --run qwen_vllm_base_val \
        --tag preset=base --tag gpu=L4 --gpu-log gpu_logs/base_val_r1.csv

Reads HARNESS_OUT_DIR/<run>/summary.jsonl and, if present, vllm_metrics.json. Needs WANDB_API_KEY
(or `wandb login`); the project comes from WANDB_PROJECT (default hpml-team36). Only scores,
timings and token counts are logged, never scenario text or answers.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics

from common.paths import out_dir


def _gpu_stats(path: str) -> dict:
    """Mean and max of an nvidia-smi CSV written by serving/vm/gpu_log.sh."""
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    head = [h.strip().split(" [")[0] for h in rows[0]]
    cols = {h: [] for h in head}
    for r in rows[1:]:
        for h, v in zip(head, r):
            try:
                cols[h].append(float(v))
            except ValueError:
                pass
    out = {}
    for h in ("utilization.gpu", "utilization.memory", "memory.used", "power.draw"):
        if cols.get(h):
            out[f"gpu/{h}_mean"] = statistics.fmean(cols[h])
            out[f"gpu/{h}_max"] = max(cols[h])
    return out


def _flatten(d: dict, prefix: str) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out |= _flatten(v, f"{prefix}{k}/")
        elif isinstance(v, (int, float)) and v is not None:
            out[f"{prefix}{k}"] = v
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run folder name under HARNESS_OUT_DIR")
    p.add_argument("--tag", action="append", default=[], help="key=value, e.g. preset=fp8")
    p.add_argument("--gpu-log", help="CSV from serving/vm/gpu_log.sh")
    args = p.parse_args()

    import wandb  # optional dependency: uv run --with wandb

    run_dir = out_dir() / args.run
    records = [json.loads(line) for line in (run_dir / "summary.jsonl").read_text(encoding="utf-8").splitlines()]
    secs = sorted(r["seconds"] for r in records)
    config = dict(t.split("=", 1) for t in args.tag) | {"run": args.run, "n_runs": len(records)}
    metrics = {
        "score/closeness": statistics.fmean(r["closeness"] for r in records),
        "score/strict": statistics.fmean(r["strict"] for r in records),
        "latency/question_p50_s": statistics.median(secs),
        "latency/question_p90_s": secs[min(len(secs) - 1, int(0.9 * len(secs)))],
        "tokens/prompt_per_question": statistics.fmean(r["input_tokens"] for r in records),
        "tokens/output_per_question": statistics.fmean(r["output_tokens"] for r in records),
        "calls/per_question": statistics.fmean(r["calls"] for r in records),
        "errors": sum(1 for r in records if r.get("error")),
    }
    server = run_dir / "vllm_metrics.json"
    if server.exists():
        d = json.loads(server.read_text(encoding="utf-8"))
        config |= {"vllm_version": d.get("version"), "cache_config": d.get("cache_config"),
                   "models": d.get("models")}
        metrics |= _flatten({k: v for k, v in d.items() if k not in ("models", "cache_config", "version")}, "server/")
    if args.gpu_log:
        metrics |= _gpu_stats(args.gpu_log)

    run = wandb.init(project=os.environ.get("WANDB_PROJECT", "hpml-team36"), name=args.run, config=config,
                     job_type="eval")
    run.log(metrics)
    run.summary.update(metrics)
    table = wandb.Table(columns=["scenario_id", "rep", "closeness", "seconds", "input_tokens", "output_tokens"])
    for r in records:
        table.add_data(r["scenario_id"], r["rep"], r["closeness"], r["seconds"], r["input_tokens"], r["output_tokens"])
    run.log({"per_question": table})
    run.finish()


if __name__ == "__main__":
    main()
