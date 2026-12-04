"""Run the final Test evaluation or rehearse the same path on two Train questions.

The default is the full Test split. Run Test once, after the configuration is
frozen. Record Test access in docs/exposure-log.md after the run.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from common.paths import out_dir
from evaluation.scenario import final_evaluation
from harness import run
from profiling.checkpoints import atomic_json


def _positive_rate(value: str) -> float:
    rate = float(value)
    if not math.isfinite(rate) or rate <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite hourly VM rate")
    return rate


def _report(path: Path, hourly_rate: float) -> dict:
    def read_json(name: str) -> dict:
        return json.loads((path / name).read_text(encoding="utf-8"))

    rows = [json.loads(line) for line in (path / "summary.jsonl").read_text(encoding="utf-8").splitlines()]
    timing = read_json("batch_timing.json")
    metrics_file = path / "vllm_metrics.json"
    engine = read_json(metrics_file.name) if metrics_file.is_file() else {}
    finishes: Counter[str] = Counter()
    compactions: Counter[str] = Counter()
    for row in rows:
        finishes.update(row["finish_reasons"])
        compactions.update(row.get("a5_compaction_count", {}))
    seconds = timing["seconds"]
    client_tokens = sum(row["output_tokens"] for row in rows)
    engine_tokens = engine.get("generation_tokens")
    completed = sum(not row.get("error") for row in rows)
    compute_usd = seconds * hourly_rate / 3600
    return {
        "scored": len(rows),
        "completed_no_error": completed,
        "closeness": sum(row["closeness"] for row in rows) / len(rows),
        "exact": sum(row["strict"] for row in rows),
        "active_wall_clock_s": seconds,
        "hourly_vm_usd": hourly_rate,
        "estimated_active_compute_usd": compute_usd,
        "estimated_active_compute_usd_per_error_free_question": compute_usd / completed if completed else None,
        "client_out_tokens": client_tokens,
        "engine_out_tokens": engine_tokens,
        "output_token_parity": client_tokens > 0 and engine_tokens == client_tokens,
        "finish_reasons": dict(finishes),
        "engine_finish_reasons": engine.get("finish_reasons"),
        "a5_compaction_count": dict(compactions),
        "kv_preemptions": engine.get("preemptions"),
        "preflight_error_attempts": sum(len(row["preflight_errors"]) for row in rows),
        "client_timeouts": sum(row["client_timeouts"] for row in rows),
        "client_connection_errors": sum(row["client_connection_errors"] for row in rows),
    }


def main(argv: list[str] | None = None) -> None:
    options = argparse.ArgumentParser(prog="python -m evaluation.run_final", add_help=False, allow_abbrev=False)
    options.add_argument("--train-smoke", action="store_true",
                         help="use exactly two distinct Train --ids, with one repeat")
    options.add_argument("--hourly-vm-usd", type=_positive_rate,
                         help="enable vLLM sign-off telemetry and estimate active compute at this USD/hour rate")
    cli = sys.argv[1:] if argv is None else argv
    if any(arg == "--split" or arg.startswith("--split=") for arg in cli):
        options.error("use --train-smoke to select Train and omit --split")
    final, harness_args = options.parse_known_args(cli)
    harness_args += ["--split", "train" if final.train_smoke else "test"]
    if "-h" in harness_args or "--help" in harness_args:
        options.print_help()
        run._args(harness_args)
        return
    path = None
    if final.train_smoke or final.hourly_vm_usd is not None:
        args = run._args(harness_args)
        if final.train_smoke:
            ids = args.ids.split(",") if args.ids else []
            if len(ids) != 2 or len(set(ids)) != 2 or not all(ids) or args.repeats != 1:
                options.error("--train-smoke requires two distinct --ids and one repeat")
        if final.hourly_vm_usd is not None:
            if not args.task_model.startswith("vllm/"):
                options.error("--hourly-vm-usd requires a vLLM task model")
            if not final.train_smoke and (args.ids is not None or args.repeats != 1):
                options.error("sign-off telemetry on Test requires the whole split and one repeat")
            if not args.name or Path(args.name).name != args.name or args.name == "..":
                options.error("--name must be one directory name")
            path = out_dir() / args.name
            path.mkdir(exist_ok=False)

    with nullcontext() if final.train_smoke else final_evaluation():
        if path is None:
            run.main(harness_args)
            return
        # The callback activates the existing question observers and validated terminal scrape.
        run.main(harness_args, on_complete=lambda _: None)

    report = _report(path, final.hourly_vm_usd)
    atomic_json(path / "signoff_telemetry.json", report)
    if not report["output_token_parity"]:
        raise SystemExit("Sign-off output token parity failed; inspect signoff_telemetry.json privately.")


if __name__ == "__main__":
    main()
