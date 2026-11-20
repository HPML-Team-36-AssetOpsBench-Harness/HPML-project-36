"""Run the label-and-count harness on train or validation scenarios, score it, and
compare with the stirrup baseline for the same model.

    uv run python -m harness.run --split train --ids 51,10 \
        --task-model tokenrouter/openai/gpt-5.4-mini --baseline-model claude-opus-5 --name pilot

Outputs (private text, outside the repo) go to HARNESS_OUT_DIR/<name>/:
<scenario_id>.json per scenario, summary.jsonl, REPORT.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
import traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import dspy

from common.adapter import StaticFirstAdapter
from common.cost import cost, usd
from common.lm import make_lm
from common.paths import out_dir
from evaluation.aob_scorer import official_scores
from evaluation.scenario import load_scenario, load_split
from evaluation.score import summarize
from harness.evidence import POLICIES
from harness.label_once import LabelOnceProgram, check_tags_file
from harness.program import LabelCountProgram
from harness.dictionary import build_dictionary
from harness.records import load_records
from harness.tagging import tag_all

SAVED_FIELDS = ("answer", "counted_ids", "counted_ids_complete", "spec", "value_counts", "checks", "note_labels", "code",
                "aggregation_error", "format_issues", "first_answer", "reasks", "review", "counted_profile",
                "instruction_hash", "examples", "exploration", "exploration_findings")


def selection_profile(program, args):
    """Runtime settings not included in a DSPy predictor-state file."""
    keys = ("robust_code", "explore_rounds", "review_rounds", "scheme_examples", "code_guidelines",
            "term_report", "tag_check", "tag_model", "dictionary_model", "dictionary_edits", "counting_rules")
    optional = {key: getattr(program, key) for key in ("rewrite_zero_once", "worked_examples", "examples_run",
                                                       "exact_samples", "literal_check", "helpers")
                if getattr(program, key)}
    return {**optional,
            **{key: getattr(program, key) for key in keys}, "task_model": args.task_model,
            "tags_file": str(Path(program.tags_file).resolve()) if program.tags_file else None,
            "temperature": args.temperature, "max_tokens": args.max_tokens,
            "reasoning": "off" if args.reasoning == "off" else os.environ.get("LM_REASONING", "default")}


def make_program(args):
    if args.program == "label_once":
        edits = open(args.dictionary_edits, encoding="utf-8").read() if args.dictionary_edits else None
        rules = open(args.counting_rules, encoding="utf-8").read() if args.counting_rules else None
        program = LabelOnceProgram.fixed(tag_model=args.tag_model or args.task_model, explore_rounds=args.explore_rounds,
                                   review_rounds=args.review_rounds, dictionary_model=args.dictionary_model,
                                   dictionary_edits=edits, counting_rules=rules, tags_file=args.tags_file,
                                   scheme_examples=args.scheme_examples, code_guidelines=not args.no_code_guidelines,
                                   term_report=not args.no_term_report, tag_check=args.tag_check,
                                   robust_code=args.robust_code, rewrite_zero_once=args.rewrite_zero_once, worked_examples=args.worked_examples,
                                   examples_run=args.examples_run, exact_samples=args.exact_samples,
                                   literal_check=args.literal_check, helpers=args.helpers,
                                   exploration_policy=args.exploration_policy)
    else:
        program = LabelCountProgram(batch_size=args.batch_size)
    if args.program_file:  # e.g. GEPA's optimized program.json
        profile_path = Path(args.program_file).with_suffix(".profile.json")
        if profile_path.exists():
            saved = json.loads(profile_path.read_text(encoding="utf-8"))
            if args.program != "label_once" or selection_profile(program, args) != saved:
                raise ValueError("Runner configuration differs from the selected GEPA profile")
        program.load(args.program_file)
    return program


def prediction_json(pred) -> str:
    return json.dumps({k: pred[k] for k in SAVED_FIELDS if k in pred}, indent=1, default=str)


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["train", "val", "test"], required=True,
                   help="test only works through evaluation/run_final.py")
    p.add_argument("--ids", help="comma-separated subset of the split; default: the whole split")
    p.add_argument("--program", choices=["per_question", "label_once"], default="per_question")
    p.add_argument("--task-model", required=True)
    p.add_argument("--tag-model", help="label_once: model that tags the notes once (default: task model)")
    p.add_argument("--dictionary-model",
                   help="label_once: pass the tags through the term dictionary built by this model (default: off)")
    p.add_argument("--dictionary-edits",
                   help="label_once: file of learned term -> class edits (optimize/knowledge_gepa.py), applied last")
    p.add_argument("--counting-rules",
                   help="label_once: file of learned counting conventions (optimize/rules_gepa.py)")
    p.add_argument("--no-code-guidelines", action="store_true",
                   help="label_once: do not give the code writer the annotation guidelines (ablation)")
    p.add_argument("--no-term-report", action="store_true",
                   help="label_once: do not give the code writer the term report (ablation)")
    p.add_argument("--scheme-examples", action="store_true",
                   help="label_once: give every term the public MaintIE scheme lists as a class example that class")
    p.add_argument("--reasoning", choices=["default", "off"], default="default",
                   help="tokenrouter models: 'off' switches thinking off (e.g. Qwen 3.5), for tagging and answering")
    p.add_argument("--rewrite-zero-once", action="store_true",
                   help="label_once: rewrite a confirmed zero once; keep the original on parse or execution failure")
    p.add_argument("--robust-code", action="store_true",
                   help="label_once, small models: clean up messy code replies (several versions, prose, JSON), "
                        "accept a bare return value as the answer, one more attempt")
    p.add_argument("--worked-examples", type=int, default=0, metavar="K",
                   help="label_once, small models: show K solved training questions with their code "
                        "(from --examples-run; leave-one-out on training; never validation or test)")
    p.add_argument("--examples-run", default=None,
                   help="comma-separated training runs the worked examples come from, in order of preference "
                        "(answers scored at least 0.9; default: harness.examples.DEFAULT_RUNS)")
    p.add_argument("--literal-check", action="store_true",
                   help="label_once with --robust-code, small models: when nothing is counted, name the code's "
                        "strings that match no class, relation type or field exactly, and retry up to twice")
    p.add_argument("--exact-samples", action="store_true",
                   help="label_once, small models: show sample rows exactly as aggregate(rows) receives them")
    p.add_argument("--helpers", action="store_true",
                   help="label_once, small models: define tag-access helper functions (find_entities, has_entity, "
                        "find_relations, entity_classes) in the code's scope and document them in the prompt")
    p.add_argument("--tag-check", action="store_true",
                   help="label_once: re-ask once when the counting code never reads the tags (keyword matching only)")
    p.add_argument("--tags-file",
                   help="label_once: use this cached tag file instead of tagging (overrides --tag-model and "
                        "--dictionary-model)")
    p.add_argument("--program-file", help="load saved instructions, e.g. GEPA's program.json")
    p.add_argument("--baseline-model", help="model name in baseline_scores.jsonl to compare against")
    p.add_argument("--explore-rounds", type=int, default=0,
                   help="label_once: rounds of looking at the data before writing the counting code")
    exploration = p.add_mutually_exclusive_group()
    exploration.add_argument("--exploration-policy", choices=POLICIES, help="Run one evidence-experiment arm.")
    exploration.add_argument("--compare-exploration", action="store_true",
                             help="Compare all three evidence-experiment arms, interleaved by scenario.")
    p.add_argument("--review-rounds", type=int, default=0,
                   help="label_once: rounds of check-and-repair after the first answer")
    p.add_argument("--repeats", type=int, default=1, help="independent runs per scenario")
    p.add_argument("--batch-size", type=int, default=150)
    p.add_argument("--threads", type=int, default=2, help="scenarios run in parallel")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--name", required=True, help="run folder name under HARNESS_OUT_DIR")
    args = p.parse_args()
    if args.exploration_policy or args.compare_exploration:
        if args.program != "label_once" or not args.tags_file or args.split == "test":
            p.error("evidence exploration requires label_once, a frozen --tags-file, and train or val")
        if args.explore_rounds or args.program_file:
            p.error("evidence exploration owns the exploration policy and predictor setup")
        if args.compare_exploration and args.threads != 1:
            p.error("paired exploration requires --threads 1 to measure serial rollout latency")
        if args.worked_examples < 0:
            p.error("worked examples must be non-negative")
        if args.repeats < 1 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.name):
            p.error("evidence exploration requires positive repeats and a simple run name")
    return args


def run_one(sid: str, rep: int, args, run_dir) -> dict:
    lm = make_lm(args.task_model, temperature=args.temperature, max_tokens=args.max_tokens)
    scenario = load_scenario(sid)
    start = time.perf_counter()
    record = {"scenario_id": sid, "rep": rep}
    policy = args.exploration_policy
    name = f"{sid}_r{rep}"
    if policy:
        record["arm"] = policy
        name += f"_{policy}"
    try:
        with dspy.context(lm=lm, adapter=StaticFirstAdapter()):
            pred = make_program(args)(scenario_id=sid, question=scenario.question)
        (run_dir / f"{name}.json").write_text(prediction_json(pred), encoding="utf-8")
        record |= {"answer": pred.answer,
                   "counted": len(pred.counted_ids) if pred.get("counted_ids_complete", True) else None}
        if policy:
            record["exploration"] = pred.exploration
            record["reasks"] = pred.reasks
            record["format_issues"] = pred.format_issues
        if "checks" in pred:
            record["checks"] = {k: (len(v) if isinstance(v, list) else v) for k, v in pred.checks.items()}
        if pred.get("aggregation_error"):
            record["error"] = pred.aggregation_error
    except Exception as exc:  # noqa: BLE001 - one failed scenario must not stop the rest
        record |= {"answer": "", "error": f"{type(exc).__name__}: {exc}"}
        (run_dir / f"{name}.error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    record |= {"seconds": round(time.perf_counter() - start, 1), "calls": lm.calls,
               "input_tokens": lm.input_tokens, "output_tokens": lm.output_tokens,
               "cache_read_tokens": lm.cache_read_tokens, "cache_write_tokens": lm.cache_write_tokens}
    if policy:
        record.update(reported_cost_usd=lm.reported_cost_usd if lm.priced_responses else None,
                      priced_responses=lm.priced_responses)
        print(f"[{sid} r{rep} {policy}] {record['seconds']}s, {lm.calls} calls", flush=True)
    else:
        print(f"[{sid} r{rep}] answer={record['answer'][:80]!r} {record.get('error', '')} "
              f"({record['seconds']}s, {lm.calls} calls)", flush=True)
    return record


def baseline_for(model: str | None) -> dict[str, dict]:
    if not model:
        return {}
    path = out_dir() / "baseline" / "baseline_scores.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    by_sid: dict[str, list[dict]] = {}
    for r in rows:
        if r["model"] == model:
            by_sid.setdefault(r["scenario_id"], []).append(r)
    return {sid: {"strict": sum(r["strict"] for r in rs) / len(rs),
                  "closeness": sum(r["closeness"] for r in rs) / len(rs),
                  "within_1": sum(r["within_1"] for r in rs) / len(rs),
                  "answer": rs[0]["answer"]} for sid, rs in by_sid.items()}


def report(records: list[dict], base: dict, args) -> str:
    by_sid: dict[str, list[dict]] = {}
    for r in records:
        by_sid.setdefault(r["scenario_id"], []).append(r)
    reps = args.repeats
    lines = [f"# {args.name}", "",
             f"Program: `{args.program}`"
             f"{f' (explore rounds {args.explore_rounds}, review rounds {args.review_rounds})' if args.program == 'label_once' else ''}"
             f"{f', instructions from `{args.program_file}`' if args.program_file else ''}. "
             f"Task model: `{args.task_model}`"
             f"{f'; tags by `{args.tag_model or args.task_model}`' if args.program == 'label_once' else ''}"
             f"{f', term dictionary by `{args.dictionary_model}`' if args.program == 'label_once' and args.dictionary_model else ''}"
             f"{f', tags from `{args.tags_file}`' if args.program == 'label_once' and args.tags_file else ''}"
             f"{', scheme example classes' if getattr(args, 'scheme_examples', False) else ''}"
             f"{', tags check' if getattr(args, 'tag_check', False) else ''}"
             f"{', thinking off' if getattr(args, 'reasoning', 'default') == 'off' else ''}"
             f"{', robust code' if getattr(args, 'robust_code', False) else ''}"
             f"{', one zero-count rewrite' if getattr(args, 'rewrite_zero_once', False) else ''}"
             f"{', exact sample rows' if getattr(args, 'exact_samples', False) else ''}"
             f"{', literal check' if getattr(args, 'literal_check', False) else ''}"
             f"{', helper functions' if getattr(args, 'helpers', False) else ''}"
             f"{f', {args.worked_examples} worked examples from ' + (f'`{args.examples_run}`' if args.examples_run else 'the default training runs') if getattr(args, 'worked_examples', 0) else ''}"
             f"{', learned term edits' if getattr(args, 'dictionary_edits', None) else ''}"
             f"{', learned counting rules' if getattr(args, 'counting_rules', None) else ''}. "
             f"Baseline: stirrup with `{args.baseline_model}` (one run per scenario). {reps} run(s) per scenario.", "",
             "| Scenario | Baseline closeness | Harness closeness (mean) | Per run | Baseline strict "
             "| Harness strict (runs) | Harness within 1 | Tokens in/out (mean) |",
             "|---|---|---|---|---|---|---|---|"]
    for sid, rs in by_sid.items():
        b = base.get(sid, {})
        mean = sum(r["closeness"] for r in rs) / len(rs)
        lines.append(
            f"| {sid} | {b.get('closeness', float('nan')):.3f} | {mean:.3f} | "
            f"{', '.join(f'{r['closeness']:.2f}' for r in rs)} | {'yes' if b.get('strict') else 'no'} | "
            f"{sum(r['strict'] for r in rs)}/{len(rs)} | {sum(r['within_1'] for r in rs) / len(rs):.2f} | "
            f"{sum(r['input_tokens'] for r in rs) // len(rs)}/{sum(r['output_tokens'] for r in rs) // len(rs)} |")
    sids = list(by_sid)
    harness_mean = sum(sum(r["closeness"] for r in by_sid[s]) / len(by_sid[s]) for s in sids) / len(sids)
    per_rep = [sum(r["closeness"] for r in records if r["rep"] == k) / max(1, sum(1 for r in records if r["rep"] == k))
               for k in range(reps)]
    with_base = [s for s in sids if s in base]
    lines += ["",
              f"Mean harness closeness: {harness_mean:.3f} over {len(sids)} scenarios"
              f" (per run: {', '.join(f'{m:.3f}' for m in per_rep)}).",
              f"Mean baseline closeness on the same scenarios: "
              f"{sum(base[s]['closeness'] for s in with_base) / len(with_base):.3f}." if with_base else "",
              f"Strict passes per run (mean): harness {sum(r['strict'] for r in records) / reps:.1f}, "
              f"baseline {sum(base[s]['strict'] for s in with_base):.0f}.",
              f"Tokens: {sum(r['input_tokens'] for r in records)} in "
              f"(of which {sum(r.get('cache_read_tokens', 0) for r in records)} read from cache, "
              f"{sum(r.get('cache_write_tokens', 0) for r in records)} written to cache) / "
              f"{sum(r['output_tokens'] for r in records)} out. Estimated cost of this run (list price, "
              f"tagging and dictionary not included): "
              f"{usd(cost(args.task_model, sum(r['input_tokens'] for r in records), sum(r['output_tokens'] for r in records), sum(r.get('cache_read_tokens', 0) for r in records), sum(r.get('cache_write_tokens', 0) for r in records)))}."]
    return "\n".join(lines) + "\n"


def paired_rollouts(ids: list[str], args: argparse.Namespace, run_dir: Path) -> list[dict]:
    rng = random.Random(0)
    arm_args = {arm: argparse.Namespace(**(vars(args) | {"exploration_policy": arm})) for arm in POLICIES}
    records = []
    for rep in range(args.repeats):
        for sid in ids:
            order = rng.sample(POLICIES, len(POLICIES))
            for arm in order:
                record = run_one(sid, rep, arm_args[arm], run_dir)
                records.append(record)
                with (run_dir / "paired-rollouts.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(record) + "\n")
    return records


def write_comparison(records: list[dict], run_dir: Path) -> None:
    summary = {}
    for arm in POLICIES:
        rows = [row for row in records if row["arm"] == arm]
        n = len(rows)
        billed = [r["reported_cost_usd"] for r in rows if r["reported_cost_usd"] is not None]
        summary[arm] = {"rollouts": n, "strict_passes": sum(r["strict"] for r in rows),
                        "mean_closeness": sum(r["closeness"] for r in rows) / n,
                        "mean_seconds": sum(r["seconds"] for r in rows) / n,
                        "errors": sum(bool(r.get("error")) for r in rows),
                        "rounds_requested": sum(r.get("exploration", {}).get("rounds_requested", 0) for r in rows),
                        "rounds_completed": sum(r.get("exploration", {}).get("rounds_completed", 0) for r in rows),
                        "reported_cost_usd": sum(billed) if billed else None,
                        **{k: sum(r[k] for r in rows) for k in ("calls", "input_tokens", "output_tokens",
                                                                 "cache_read_tokens", "cache_write_tokens",
                                                                 "priced_responses")}}
    (run_dir / "exploration-comparison.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    args = _args()
    if args.reasoning == "off":
        os.environ["LM_REASONING"] = "off"  # read by common.lm.make_lm, for every LM this run builds
    if args.program_file:
        make_program(args)  # fail before warmup or scoring on an incompatible selection
    split = load_split(args.split)
    ids = args.ids.split(",") if args.ids else split
    outside = [i for i in ids if i not in split]
    if outside:
        raise SystemExit(f"not in the {args.split} split: {outside}")
    experiment = args.exploration_policy or args.compare_exploration
    if experiment and len(ids) != len(set(ids)):
        raise ValueError("evidence comparisons require unique scenario IDs")
    run_dir = out_dir() / args.name
    run_dir.mkdir(parents=True, exist_ok=not experiment, mode=0o700)
    if experiment:
        raw_tags = Path(args.tags_file).read_bytes()
        snapshot = run_dir / "tags.snapshot.json"
        snapshot.write_bytes(raw_tags)
        check_tags_file(str(snapshot))
        if args.worked_examples:
            from harness.examples import DEFAULT_RUNS, load_pool
            if len(load_pool(args.examples_run or DEFAULT_RUNS)) < args.worked_examples:
                raise ValueError("insufficient training worked examples for this comparison")
        config = {**vars(args), "ids": ids, "tags_sha256": hashlib.sha256(raw_tags).hexdigest(),
                  "effective_reasoning": os.environ.get("LM_REASONING", "default"),
                  "pairing_seed": 0 if args.compare_exploration else None}
        (run_dir / "exploration-config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        args.tags_file = str(snapshot)

    for sid in ids:  # CouchDB holds one scenario at a time: load serially before running in parallel
        load_records(sid)
        if args.program == "label_once" and not args.tags_file:
            tag_all(sid, args.tag_model or args.task_model)
            if args.dictionary_model:  # build once, before the threads start
                build_dictionary(sid, args.tag_model or args.task_model, args.dictionary_model)

    if args.compare_exploration:
        records = paired_rollouts(ids, args, run_dir)
    else:
        tasks = [(sid, rep) for rep in range(args.repeats) for sid in ids]
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            records = list(pool.map(lambda t: run_one(t[0], t[1], args, run_dir), tasks))

    golds = [load_scenario(r["scenario_id"], with_answer=True).ground_truth for r in records]
    for r, official in zip(records, official_scores([(g, r["answer"]) for g, r in zip(golds, records)]), strict=True):
        s = summarize(official)
        if experiment and r.get("error"):
            s = {"strict": False, "closeness": 0.0, "within_1": 0.0, "keys": []}
        r |= {k: s[k] for k in ("strict", "closeness", "within_1")} | {"keys": s["keys"]}

    with (run_dir / "summary.jsonl").open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    if args.compare_exploration:
        write_comparison(records, run_dir)
        print(f"Wrote exploration-comparison.json and paired {args.split} records.")
    else:
        text = report(records, baseline_for(args.baseline_model), args)
        (run_dir / "REPORT.md").write_text(text, encoding="utf-8")
        print("\n" + text)


if __name__ == "__main__":
    main()
