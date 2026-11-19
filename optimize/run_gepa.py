"""GEPA on the label-once harness (H2).

GEPA rewrites the instructions of the counting-code writer. Train scenarios give feedback
to the reflection model; validation scenarios select candidates. Test scenarios cannot
be loaded here.

Reflection sees only fixed training outcome categories. Raw predictor inputs, outputs,
error messages and answer keys stay out of the reflection prompt.

    uv run python -m optimize.run_gepa --train-ids 51,10,31,36,1,44,54 \
        --task-model anthropic/claude-opus-5 --reflection-model anthropic/claude-opus-5-5 \
        --max-metric-calls 70 --name gepa_smoke
"""

from __future__ import annotations

import argparse
import json
import os
from statistics import mean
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
from harness.label_once import LabelOnceProgram, WriteCountingCodeAfterExplore, check_tags_file
from harness.records import load_records
from harness.run import selection_profile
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


WRITER = "write_code.predict"
COUNTING_RULES = {
    "filter": "Include a work order only when its evidence satisfies the question's inclusion and exclusion criteria.",
    "group": "Assign each qualifying occurrence to the requested group using its own linked activity and object.",
    "deduplicate": "Use the counting unit in the question: count each work order once per requested group for work-order counts, and keep distinct occurrences for occurrence counts.",
}
OUTCOMES = {
    "execution_failed": "The counting program failed to produce a usable result.",
    "missing_ids": "The answer missed the target and did not provide complete contributing row IDs.",
    "prefix_repair": "The answer missed the target and triggered the object-class prefix repair.",
    "format_error": "The submitted answer has a format issue.",
    "answer_mismatch": "The submitted answer did not match the expected result.",
    "correct": "The submitted answer matched the expected result.",
}


def make_metric(log_path, train_ids, scoring_errors, *, seed_hash=None):
    train_ids = frozenset(train_ids)
    if train_ids and not seed_hash:
        raise ValueError("Training rollout logging requires the seed instruction hash")

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        if pred.get("aggregation_error"):
            outcome, score, strict = "execution_failed", 0.0, False
        else:
            try:
                scored = summarize(official_scores([(gold.answer, pred.answer)])[0])
            except Exception as exc:
                # DSPy may convert a worker exception to a zero. Invalidate the run.
                with _LOG_LOCK:
                    if not scoring_errors:
                        scoring_errors.append(exc)
                raise
            score, strict = scored["closeness"], scored["strict"]
            if scored["strict"]:
                outcome = "correct"
            elif pred.get("format_issues"):
                outcome = "format_error"
            elif any(reason.startswith("nothing counted") for reason in pred.get("reasks", [])):
                outcome = "prefix_repair"
            elif pred.get("counted_ids_complete") is False:
                outcome = "missing_ids"
            else:
                outcome = "answer_mismatch"

        record = {"instruction_hash": pred.get("instruction_hash"), "scenario_id": gold.scenario_id,
                  "outcome": outcome, "closeness": score, "strict": strict}
        try:
            with _LOG_LOCK:
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
                # DSPy asks for per-predictor feedback again on the same prediction.
                if gold.scenario_id in train_ids and pred_name is None:
                    if not record["instruction_hash"]:
                        raise ValueError("Training prediction is missing its instruction hash")
                    rollout = {**record, "arm": "seed" if record["instruction_hash"] == seed_hash else "candidate",
                               "code": pred.code, "answer": pred.answer,
                               "reasks": pred.get("reasks", [])}
                    with log_path.with_name("train_rollouts.jsonl").open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rollout) + "\n")
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            # DSPy can catch metric exceptions; prevent selection with an incomplete audit log.
            with _LOG_LOCK:
                if not scoring_errors:
                    scoring_errors.append(exc)
            raise
        feedback = OUTCOMES[outcome] if gold.scenario_id in train_ids else ""
        return dspy.Prediction(score=score, strict=strict, feedback=feedback)

    return metric


def select_writer(state, trajectories, subsample_scores, candidate_idx, candidate):
    return [WRITER]


def propose_writer(candidate, reflective_dataset, components_to_update):
    # DSPy also supplies raw inputs/outputs and its own parse-error feedback.
    # Build fresh LM inputs from recognized metric categories only.
    if components_to_update != [WRITER]:
        raise ValueError("Only the counting-code writer can be optimized")
    outcomes = [row["Feedback"] for row in reflective_dataset[WRITER]
                if row.get("Feedback") in OUTCOMES.values()]
    if not outcomes:
        return {WRITER: candidate[WRITER]}
    signature = dspy.Signature("current_instruction, training_outcomes, allowed_rules -> rule_ids",
        instructions="Select the smallest useful set of counting rules. Return comma-separated rule IDs "
                     "from allowed_rules, or keep to leave the current instruction unchanged.")
    proposal = dspy.Predict(signature)(current_instruction=candidate[WRITER], training_outcomes=outcomes,
                                       allowed_rules=COUNTING_RULES)
    selected = {item.strip() for item in proposal.rule_ids.split(",")}
    if not selected.issubset(COUNTING_RULES):
        return {WRITER: candidate[WRITER]}
    rules = [rule for key, rule in COUNTING_RULES.items() if key in selected]
    return {WRITER: "\n".join([WriteCountingCodeAfterExplore.instructions, *rules])}


def compare_on_validation(seed, candidate, examples, metric):
    """Compare the frozen finalist once per ID. A tie retains the seed."""
    if not examples:
        raise ValueError("Validation requires at least one example")
    changed = candidate.instruction_hash() != seed.instruction_hash()
    pairs = []
    for ex in examples:
        inputs = dict(ex.inputs())
        seed_score = metric(ex, seed(**inputs))
        candidate_score = metric(ex, candidate(**inputs)) if changed else seed_score
        pairs.append({"scenario_id": ex.scenario_id, "seed": seed_score.score, "candidate": candidate_score.score,
                      "seed_strict": seed_score.strict, "candidate_strict": candidate_score.strict})
    promote = mean(p["candidate"] for p in pairs) > mean(p["seed"] for p in pairs)
    return candidate if promote else seed, pairs


def _args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-ids", required=True, help="comma-separated train scenario IDs")
    p.add_argument("--val-ids", help="comma-separated subset of the val split; default: all of it")
    p.add_argument("--task-model", required=True)
    p.add_argument("--tag-model", help="default: task model")
    p.add_argument("--tags-file", help="use the same frozen tag cache as the baseline")
    p.add_argument("--max-tokens", type=int, default=32000)
    p.add_argument("--reasoning", choices=["default", "off"], default="default")
    p.add_argument("--temperature", type=float, default=1.0)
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
    if not val_ids or len(set(train_ids)) != len(train_ids) or len(set(val_ids)) != len(val_ids):
        raise SystemExit("Use nonempty splits and unique scenario IDs")
    if set(train_ids) & set(val_ids):
        raise SystemExit("Training and validation IDs overlap")
    if bad:
        raise SystemExit(f"IDs outside their split: {bad}")

    if args.tags_file is not None:
        try:
            check_tags_file(args.tags_file)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Invalid --tags-file: {exc}") from exc

    if args.reasoning == "off":
        os.environ["LM_REASONING"] = "off"
    tag_model = args.tag_model or args.task_model
    for sid in train_ids:  # one CouchDB load at a time, before any threads start
        load_records(sid)
        if not args.tags_file:
            tag_all(sid, tag_model)

    run_dir = out_dir() / f"{datetime.now():%Y%m%d-%H%M%S}_{args.name}"
    run_dir.mkdir(mode=0o700, parents=True)
    task_lm = make_lm(args.task_model, max_tokens=args.max_tokens, temperature=args.temperature)
    reflection_lm = make_lm(args.reflection_model, max_tokens=32000)
    dspy.configure(lm=task_lm, adapter=StaticFirstAdapter())
    meter = Meter(task=task_lm, reflection=reflection_lm)

    trainset = _examples(train_ids)
    program = LabelOnceProgram.fixed(tag_model=tag_model, tags_file=args.tags_file, robust_code=True,
                                     rewrite_zero_once=True)
    seed_hash = program.instruction_hash()
    scoring_errors = []
    metric = make_metric(run_dir / "metric_log.jsonl", train_ids, scoring_errors, seed_hash=seed_hash)
    optimizer = dspy.GEPA(
        metric=metric,
        instruction_proposer=propose_writer,
        use_merge=False,
        component_selector=select_writer,
        max_metric_calls=args.max_metric_calls,
        reflection_lm=reflection_lm,
        num_threads=args.threads,
        seed=args.seed,
        log_dir=str(run_dir / "gepa"),
        track_stats=True,
    )
    with meter.phase("gepa"):
        finalist = optimizer.compile(program, trainset=trainset, valset=trainset)
    if scoring_errors:
        raise RuntimeError("Training scoring or rollout logging failed during optimization") from scoring_errors[0]
    if _LEAK.search(finalist.write_code.predict.signature.instructions):
        raise RuntimeError("Refusing finalist with a record identifier in the instruction")
    with meter.phase("paired_validation"):
        optimized, pairs = compare_on_validation(program, finalist, _examples(val_ids), metric)
    (run_dir / "program.profile.json").write_text(json.dumps(selection_profile(optimized, args), indent=2),
                                                encoding="utf-8")
    optimized.save(str(run_dir / "program.json"))
    instruction = optimized.write_code.predict.signature.instructions
    (run_dir / "instruction.txt").write_text(instruction, encoding="utf-8")

    record = {
        "name": args.name, "task_model": args.task_model, "tag_model": tag_model,
        "tags_file": args.tags_file, "max_tokens": args.max_tokens, "temperature": args.temperature,
        "reflection_model": args.reflection_model, "max_metric_calls": args.max_metric_calls,
        "train_ids": train_ids, "val_ids": val_ids,
        "seed_instruction_hash": seed_hash, "best_instruction_hash": optimized.instruction_hash(),
        "robust_code": True, "rewrite_zero_once": True, "reasoning": os.environ.get("LM_REASONING", "default"),
        "selected": "seed" if optimized is program else "candidate",
        "candidate_instruction_hash": finalist.instruction_hash(), "validation_pairs": pairs,
        "val_strict_passes_seed": sum(p["seed_strict"] for p in pairs),
        "val_strict_passes_candidate": sum(p["candidate_strict"] for p in pairs),
        "val_closeness_seed": mean(p["seed"] for p in pairs),
        "val_closeness_candidate": mean(p["candidate"] for p in pairs),
        "phases": meter.phases,
    }
    (run_dir / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))
    print(f"\nOptimized instruction:\n{instruction}")


if __name__ == "__main__":
    main()
