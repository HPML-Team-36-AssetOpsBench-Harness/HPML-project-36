"""Publish the project's experiment record to Weights & Biases: one W&B run per experiment run,
each with its hardware, dtype, batch/context, warm-up, repetitions, baseline and metrics.

    uv run --with wandb python -m profiling.wandb_sync            # everything below
    uv run --with wandb python -m profiling.wandb_sync --dry-run  # print what would be logged

Needs WANDB_API_KEY, WANDB_ENTITY and WANDB_PROJECT (e.g. in .env). Re-running updates the same
W&B runs (stable IDs), so it is safe to run again after new results land.

Sources, in W&B groups:
- heldout-accuracy: published held-out aggregates (docs/results-overview.md). Validation and test
  are logged as aggregates only, never per question.
- small-model-ladder: the Qwen 9B training ladder (per-question table) and validation runs
  (aggregates only), read from HARNESS_OUT_DIR/<run>/summary.jsonl.
- serving-pilot: every row of the pilot CSVs in serving/ (one batch per arm, 8 training questions).
- serving-final: the final repeat session (serving/final-metrics.csv and the fixed-length replays).
Only IDs, scores, timings and token counts are logged, never scenario text or answers.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics

from common.paths import REPO_ROOT, out_dir

API = {"hardware": "hosted API (provider hardware not disclosed)", "dtype": "not exposed by provider",
       "warmup": "none", "client": "Windows 11 laptop, Intel Core Ultra 9 275HX, 32 GB RAM"}
L4 = {"hardware": "1x NVIDIA L4 24GB, GCP g2-standard-8 Spot (8 vCPU, 32 GB)",
      "software": "vLLM 0.22.0, PyTorch 2.11.0+cu129, CUDA 12.9", "model": "Qwen/Qwen3.5-9B",
      "context": 65536, "warmup": "none (cold server per arm)", "sampling": "temperature 0, thinking off",
      "max_output_tokens_per_call": 32000}
PRESET_DTYPE = {"base": "BF16", "prefix": "BF16", "mtp": "BF16", "fp8": "FP8 (online)",
                "fp8-mtp": "FP8 (online)", "mtp-fp8-kv": "BF16 weights, FP8 KV cache", "api": "not exposed"}

# Published held-out results (docs/results-overview.md); per-question val/test scores are never logged.
HELDOUT = [
    ("ours-sonnet5", {"agent": "label-once harness", "model": "claude-sonnet-5", "batch": "4 questions in parallel",
                      "repetitions": 2, "baseline": "stirrup-opus5", "context": "~22k prompt/call, 32k output cap"},
     {"closeness/val": 0.581, "closeness/test": 0.585, "closeness/heldout32": 0.583,
      "test/latency_p50_s": 58, "test/latency_p90_s": 138, "test/calls_per_q": 3.1,
      "test/prompt_tokens_per_q": 68700, "test/output_tokens_per_q": 7700, "test/usd_per_q": 0.15}),
    ("stirrup-sonnet5", {"agent": "stirrup", "model": "claude-sonnet-5", "batch": "1 question at a time",
                         "repetitions": 1, "context": "grows per turn, 30-turn cap"},
     {"closeness/val": 0.403, "closeness/test": 0.458, "closeness/heldout32": 0.436, "p_vs_ours": 0.025}),
    ("stirrup-opus5", {"agent": "stirrup", "model": "claude-opus-5", "batch": "1 question at a time",
                       "repetitions": 1, "context": "grows per turn, 30-turn cap"},
     {"closeness/val": 0.577, "closeness/test": 0.374, "closeness/heldout32": 0.456, "p_vs_ours": 0.036,
      "test/usd_per_q": 2.20}),
    ("ours-qwen9b", {"agent": "label-once harness + small-model options", "model": "qwen3.5-9b via TokenRouter",
                     "batch": "3 questions in parallel", "repetitions": 2, "sampling": "temperature 1, thinking on",
                     "baseline": "stirrup-qwen9b", "context": "~16k prompt/call, 32k output cap"},
     {"closeness/val": 0.421, "closeness/test": 0.433, "closeness/heldout32": 0.428, "p_vs_stirrup_opus5": 0.62,
      "test/latency_p50_s": 360, "test/latency_p90_s": 681, "test/calls_per_q": 3.8,
      "test/prompt_tokens_per_q": 59700, "test/output_tokens_per_q": 40600, "test/usd_per_q": 0.010}),
    ("stirrup-qwen9b", {"agent": "stirrup", "model": "qwen3.5-9b via TokenRouter", "batch": "1 question at a time",
                        "repetitions": 1, "sampling": "thinking off", "context": "grows per turn, 30-turn cap"},
     {"closeness/val": 0.217, "closeness/test": 0.234, "closeness/heldout32": 0.227, "p_vs_ours": 0.010,
      "test/model_time_p50_s": 420, "test/calls_per_q": 30, "test/prompt_tokens_per_q": 1145000,
      "test/output_tokens_per_q": 9300, "test/usd_per_q": 0.09}),
]

# Qwen 9B small-model ladder (hosted API, thinking on, temperature 1, 3 questions in parallel).
LADDER = [
    ("t1_qwen9b_train_on_robust", "train", "+ robust code"),
    ("t2_qwen9b_train_on_robust_examples", "train", "+ worked examples"),
    ("t3_qwen9b_train_on_robust_examples_exact", "train", "+ exact sample rows"),
    ("t4_qwen9b_train_on_robust_examples_exact_literal", "train", "+ literal check"),
    ("t5_qwen9b_train_on_all_helpers", "train", "+ helper functions"),
    ("v1_qwen9b_val_on_robust", "val", "+ robust code"),
    ("v3_qwen9b_val_on_examples_exact", "val", "+ examples + exact rows"),
    ("v5_qwen9b_val_on_examples_exact_literal", "val", "+ literal check"),
    ("v6_qwen9b_val_on_all_helpers", "val", "+ helper functions"),
]

PILOT_CSVS = ["train-metrics.csv", "validation-metrics.csv", "scheduler-metrics.csv",
              "kv-cache-metrics.csv", "mtp-width-metrics.csv"]


def _id(*parts: str) -> str:
    return hashlib.sha1("/".join(parts).encode()).hexdigest()[:20]


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None  # drop NaN


def _summary_metrics(records: list[dict], per_question: bool) -> tuple[dict, list | None]:
    secs = sorted(r["seconds"] for r in records)
    m = {"closeness": statistics.fmean(r["closeness"] for r in records),
         "strict": statistics.fmean(int(r["strict"]) for r in records),
         "question_runs": len(records),
         "latency_p50_s": statistics.median(secs),
         "latency_p90_s": secs[min(len(secs) - 1, int(0.9 * len(secs)))],
         "prompt_tokens_per_q": statistics.fmean(r["input_tokens"] for r in records),
         "output_tokens_per_q": statistics.fmean(r["output_tokens"] for r in records),
         "calls_per_q": statistics.fmean(r["calls"] for r in records),
         "zero_counts": sum(1 for r in records if r.get("counted") == 0),
         "errors": sum(1 for r in records if r.get("error"))}
    rows = None
    if per_question:
        rows = [[str(r["scenario_id"]), r.get("rep", 0), r["closeness"], r["seconds"], r["input_tokens"],
                 r["output_tokens"]] for r in records]
    return m, rows


def collect() -> list[dict]:
    """Every W&B run to publish: {group, name, config, metrics, table}."""
    runs = []
    for name, cfg, metrics in HELDOUT:
        runs.append({"group": "heldout-accuracy", "name": name, "config": API | cfg | {"split": "val 13 + test 19"},
                     "metrics": metrics})
    for name, split, step in LADDER:
        path = out_dir() / name / "summary.jsonl"
        if not path.exists():
            continue
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        metrics, table = _summary_metrics(records, per_question=(split == "train"))
        cfg = API | {"agent": "label-once harness", "model": "qwen3.5-9b via TokenRouter", "split": split,
                     "ladder_step": step, "batch": "3 questions in parallel", "sampling": "temperature 1, thinking on",
                     "repetitions": 1 if split == "train" else 2, "baseline": LADDER[0][0] if split == "train"
                     else "v1_qwen9b_val_on_robust", "tags": "Claude Sonnet 5 one-time tags"}
        runs.append({"group": "small-model-ladder", "name": name, "config": cfg, "metrics": metrics, "table": table})
    for fname in PILOT_CSVS + ["final-metrics.csv"]:
        path = REPO_ROOT / "serving" / fname
        if not path.exists():
            continue
        group = "serving-final" if fname == "final-metrics.csv" else "serving-pilot"
        with path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                metrics = {k: _num(v) for k, v in row.items() if _num(v) is not None and k not in ("Clients", "N")}
                cfg = L4 | {"source": f"serving/{fname}", "preset": row["Preset"], "cache": row["Cache"],
                            "batch": f"{row['Clients']} concurrent questions", "questions": row["N"],
                            "dtype": PRESET_DTYPE.get(row["Preset"], row["Preset"]),
                            "split": "val" if "val" in row["Run"] else "train",
                            "repetitions": "1 batch per arm" if group == "serving-pilot" else "3 batches per arm",
                            "baseline": "first row of the same CSV"}
                if group == "serving-final":  # written by profiling.final_summary
                    cfg |= {"arm": row["Arm"], "repeat": row["Repeat"] or "1 (two parts)",
                            "repetition_stop": row["Repetition stop"] or "off", "max_tokens": 8000,
                            "repetitions": "1 batch" if row["Arm"] == "A" else "3 batches per arm",
                            "baseline": "arm A (BF16, no prefix cache, 1 client)"}
                if row["Preset"] == "api":
                    cfg |= API | {"model": "qwen3.5-9b via TokenRouter"}
                runs.append({"group": group, "name": row["Run"], "config": cfg, "metrics": metrics})
    replays = out_dir() / "final_replays"
    for path in sorted(replays.glob("*.json")) if replays.exists() else []:
        d = json.loads(path.read_text(encoding="utf-8"))
        server = d.get("vllm", {})
        preset = d.get("preset") or d.get("serving_preset")
        metrics = {"batch_seconds": d["batch_seconds"], "output_tokens_per_second": d["output_tokens_per_second"],
                   "request_p50_s": d["request_p50_seconds"], "request_p90_s": d["request_p90_seconds"]}
        metrics |= {f"server/{k}": v for k, v in server.items() if isinstance(v, (int, float))}
        cfg = L4 | {"workload": f"fixed-length replay: {d['requests']} requests x {d['tokens_per_request']} tokens",
                    "preset": preset, "dtype": PRESET_DTYPE.get(preset, ""),
                    "batch": f"{d['clients']} concurrent requests", "repetitions": 1, "baseline": "rp-base-c1",
                    "request_sha256": d["request_sha256"]}
        runs.append({"group": "serving-final", "name": path.stem, "config": cfg, "metrics": metrics})
    return runs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--group", help="only publish this group")
    args = p.parse_args()
    runs = [r for r in collect() if not args.group or r["group"] == args.group]
    if args.dry_run:
        for r in runs:
            print(f"{r['group']:20} {r['name']:55} {len(r['metrics'])} metrics")
        return
    import wandb  # optional dependency: uv run --with wandb

    entity, project = os.environ.get("WANDB_ENTITY"), os.environ.get("WANDB_PROJECT", "hpml-team36")
    api = wandb.Api()

    def charted(run_id: str) -> bool:
        """True once a run's metrics are in its history; charts read history, not the summary."""
        try:
            return bool(api.run(f"{entity}/{project}/{run_id}").summary.get("charted"))
        except Exception:  # noqa: BLE001 - the run does not exist yet
            return False

    for r in runs:
        run_id = _id(r["group"], r["name"])
        log_once = not charted(run_id)
        run = wandb.init(entity=entity, project=project, id=run_id, name=r["name"],
                         group=r["group"], job_type=r["group"], config=r["config"], resume="allow", reinit=True)
        if log_once:  # one history point per run, so re-running the sync does not add duplicate points
            row = dict(r["metrics"])
            if r.get("table"):
                row["per_question"] = wandb.Table(
                    columns=["scenario_id", "rep", "closeness", "seconds", "input_tokens", "output_tokens"],
                    data=r["table"])
            run.log(row)
        run.summary.update(r["metrics"] | {"charted": 1})
        run.finish()
    print(f"published {len(runs)} runs to {entity}/{project}")


if __name__ == "__main__":
    main()
