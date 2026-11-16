"""GEPA on the label-once harness (H2).

GEPA rewrites the instructions of the counting-code writer. Train scenarios give feedback
to the reflection model; validation scenarios select candidates. Test scenarios cannot
be loaded here.

Feedback per scenario: expected vs produced value per answer key, and a profile of the
notes the harness counted (tag classes, frequent words). It never says which individual
notes the answer key counts: all scenarios share the same notes, so that would leak.

    uv run python -m optimize.run_gepa --train-ids 51,10,31,36,1,44,54 \
        --task-model anthropic/claude-opus-5 --reflection-model anthropic/claude-opus-5-5 \
        --max-metric-calls 70 --name gepa_smoke
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from datetime import datetime

import dspy

from common.adapter import StaticFirstAdapter
from common.lm import make_lm
from common.meter import Meter
from common.paths import out_dir
from evaluation.aob_scorer import official_scores
from evaluation.scenario import load_scenario, load_split
from evaluation.score import summarize
from harness.label_once import LabelOnceProgram
from harness.records import load_records
from harness.tagging import tag_all

_LOG_LOCK = threading.Lock()
# Work-order numbers and asset ids must never end up in an optimized instruction.
_LEAK = re.compile(r"\bWO\d{4,}\b|\b[A-Z]{3}\d{5}\b")


def _examples(ids: list[str]) -> list[dspy.Example]:
    out = []
    for sid in ids:
        s = load_scenario(sid, with_answer=True)
        out.append(dspy.Example(scenario_id=sid, question=s.question, answer=s.ground_truth)
                   .with_inputs("scenario_id", "question"))
    return out


def _direction(gold: str, model: str) -> str:
    try:
        g, m = float(str(gold).replace(",", "")), float(str(model).replace(",", ""))
    except ValueError:
        return "matches" if gold == model else "differs"
    if g == m:
        return "correct"
    return f"{'over' if m > g else 'under'} by {abs(m - g):g}"


def make_metric(log_path):
    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        s = summarize(official_scores([(gold.answer, pred.answer)])[0])
        lines = [f"Score (closeness, 0-1): {s['closeness']:.3f}. Exact match: {'yes' if s['strict'] else 'no'}."]
        if pred.get("aggregation_error"):
            lines.append(f"The counting code failed: {pred.aggregation_error}")
        for k in s["keys"]:
            lines.append(f"- {k['key']}: expected {k['gold']}, produced {k['model']} "
                         f"({_direction(k['gold'], k['model'])})")
        prof = pred.get("counted_profile") or {}
        if prof:
            lines.append(f"The code counted {prof.get('n', 0)} notes. Among them:")
            for kind in ("states", "processes", "properties", "activities", "objects"):
                if prof.get(kind):
                    lines.append(f"  {kind}: " + ", ".join(f"{c} ({n})" for c, n in prof[kind]))
            if prof.get("words"):
                lines.append("  frequent words: " + ", ".join(f"{w} ({n})" for w, n in prof["words"]))
        with _LOG_LOCK, log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"instruction_hash": pred.get("instruction_hash"), "scenario_id": gold.scenario_id,
                                "answer": pred.answer, "strict": s["strict"], "closeness": s["closeness"],
                                "within_1": s["within_1"]}) + "\n")
        return dspy.Prediction(score=s["closeness"], feedback="\n".join(lines))

    return metric


def _args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-ids", required=True, help="comma-separated train scenario IDs")
    p.add_argument("--val-ids", help="comma-separated subset of the val split; default: all of it")
    p.add_argument("--task-model", required=True)
    p.add_argument("--tag-model", help="default: task model")
    p.add_argument("--reflection-model", required=True)
    p.add_argument("--max-metric-calls", type=int, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name", required=True)
    return p.parse_args()


def main() -> None:
    args = _args()
    train_split, val_split = load_split("train"), load_split("val")
    train_ids = args.train_ids.split(",")
    val_ids = args.val_ids.split(",") if args.val_ids else val_split
    bad = [i for i in train_ids if i not in train_split] + [i for i in val_ids if i not in val_split]
    if bad:
        raise SystemExit(f"IDs outside their split: {bad}")

    tag_model = args.tag_model or args.task_model
    for sid in train_ids + val_ids:  # one CouchDB load at a time, before any threads start
        load_records(sid)
        tag_all(sid, tag_model)

    run_dir = out_dir() / f"{datetime.now():%Y%m%d-%H%M%S}_{args.name}"
    run_dir.mkdir(parents=True)
    task_lm = make_lm(args.task_model, max_tokens=32000)
    reflection_lm = make_lm(args.reflection_model, max_tokens=32000)
    dspy.configure(lm=task_lm, adapter=StaticFirstAdapter())
    meter = Meter(task=task_lm, reflection=reflection_lm)

    trainset, valset = _examples(train_ids), _examples(val_ids)
    program = LabelOnceProgram(tag_model=tag_model)
    seed_hash = program.instruction_hash()
    optimizer = dspy.GEPA(
        metric=make_metric(run_dir / "metric_log.jsonl"),
        max_metric_calls=args.max_metric_calls,
        reflection_lm=reflection_lm,
        num_threads=args.threads,
        seed=args.seed,
        log_dir=str(run_dir / "gepa"),
        track_stats=True,
    )
    with meter.phase("gepa"):
        optimized = optimizer.compile(program, trainset=trainset, valset=valset)
    optimized.save(str(run_dir / "program.json"))

    instruction = optimized.write_code.predict.signature.instructions
    leaks = _LEAK.findall(instruction)
    (run_dir / "instruction.txt").write_text(instruction, encoding="utf-8")

    dr = getattr(optimized, "detailed_results", None)
    val_scores = list(getattr(dr, "val_aggregate_scores", []) or [])
    record = {
        "name": args.name, "task_model": args.task_model, "tag_model": tag_model,
        "reflection_model": args.reflection_model, "max_metric_calls": args.max_metric_calls,
        "train_ids": train_ids, "val_ids": val_ids,
        "seed_instruction_hash": seed_hash, "best_instruction_hash": optimized.instruction_hash(),
        "candidates": len(val_scores),
        "val_closeness_seed": val_scores[0] if val_scores else None,
        "val_closeness_best": max(val_scores) if val_scores else None,
        "leaks": leaks, "phases": meter.phases,
    }
    (run_dir / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))
    print(f"\nOptimized instruction:\n{instruction}")
    if leaks:
        raise SystemExit(f"LEAK: the optimized instruction contains record identifiers: {leaks}")


if __name__ == "__main__":
    main()
