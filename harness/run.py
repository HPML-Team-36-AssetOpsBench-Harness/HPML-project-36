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
import time
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed

import dspy

from common.adapter import StaticFirstAdapter
from common.cost import cost, usd
from common.lm import PreflightError, make_lm
from common.paths import out_dir
from profiling import checkpoints, vllm_metrics
from evaluation.aob_scorer import official_scores
from evaluation.scenario import load_scenario, load_split
from evaluation.score import summarize
from harness.direct import DirectAnswerProgram
from harness.label_once import LabelOnceProgram, load_tags_file
from harness.program import LabelCountProgram
from harness.dictionary import build_dictionary
from harness.records import load_records
from harness.tagging import tag_all

SAVED_FIELDS = ("answer", "reasoning", "knowledge", "counted_ids", "counted_ids_complete", "spec", "value_counts", "checks", "note_labels", "code",
                "aggregation_error", "format_issues", "first_answer", "reasks", "review", "counted_profile",
                "instruction_hash", "examples")


def make_program(args):
    if args.program == "label_once":
        edits = open(args.dictionary_edits, encoding="utf-8").read() if args.dictionary_edits else None
        rules = open(args.counting_rules, encoding="utf-8").read() if args.counting_rules else None
        program = LabelOnceProgram(tag_model=args.tag_model or args.task_model, explore_rounds=args.explore_rounds,
                                   review_rounds=args.review_rounds, dictionary_model=args.dictionary_model,
                                   dictionary_edits=edits, counting_rules=rules, tags_file=args.tags_file,
                                   scheme_examples=args.scheme_examples, code_guidelines=not args.no_code_guidelines,
                                   term_report=not args.no_term_report, tag_check=args.tag_check,
                                   robust_code=args.robust_code, worked_examples=args.worked_examples,
                                   examples_run=args.examples_run, exact_samples=args.exact_samples,
                                   literal_check=args.literal_check, helpers=args.helpers,
                                   adaptive_explore=args.adaptive_explore,
                                   a5_phase_caps=getattr(args, "a5_phase_caps", False),
                                   a6_concise_writer=getattr(args, "a6_concise_writer", False))
    elif args.program == "direct":
        program = DirectAnswerProgram(knowledge=args.direct_knowledge, tags_file=args.tags_file,
                                      tag_model=args.tag_model or args.task_model,
                                      scheme_examples=args.scheme_examples)
    else:
        program = LabelCountProgram(batch_size=args.batch_size)
    if args.program_file:  # e.g. GEPA's optimized program.json
        program.load(args.program_file)
    return program


def prediction_json(pred) -> str:
    return json.dumps({k: pred[k] for k in SAVED_FIELDS if k in pred}, indent=1, default=str)


def _args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["train", "val", "test"], required=True,
                   help="test only works through evaluation/run_final.py")
    p.add_argument("--ids", help="comma-separated subset of the split; default: the whole split")
    p.add_argument("--program", choices=["per_question", "label_once", "direct"], default="per_question",
                   help="direct: control that puts every note in one prompt and answers without code "
                        "(harness/direct.py)")
    p.add_argument("--direct-knowledge", choices=["none", "reference", "tags"], default="tags",
                   help="direct: knowledge given with the notes; 'tags' = the same knowledge as label_once "
                        "(MaintIE reference, guidelines and the per-note tags)")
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
    p.add_argument("--adaptive-explore", action="store_true",
                   help="label_once: request round two only when the first probe leaves an evidence gap")
    p.add_argument("--review-rounds", type=int, default=0,
                   help="label_once: rounds of check-and-repair after the first answer")
    p.add_argument("--repeats", type=int, default=1, help="independent runs per scenario")
    p.add_argument("--batch-size", type=int, default=150)
    p.add_argument("--threads", type=int, default=2, help="scenarios run in parallel")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=16000)
    p.add_argument("--vllm-single-attempt", action="store_true",
                   help="use the serving experiment's one-attempt transport")
    p.add_argument("--a5-phase-caps", action="store_true", help="cap label-once exploration and final generations")
    p.add_argument("--a6-concise-writer", action="store_true", help="request a brief writer schema-mapping plan")
    p.add_argument("--a3-context-cap", action="store_true", help="cap vLLM output with 32K context headroom")
    p.add_argument("--name", required=True, help="run folder name under HARNESS_OUT_DIR")
    p.add_argument("--record-input-digests", action="store_true", help="record private input fingerprints for paired runs")
    args = p.parse_args(argv)
    if args.adaptive_explore and (args.program != "label_once" or args.explore_rounds != 2):
        p.error("--adaptive-explore requires --program label_once --explore-rounds 2")
    if (args.a3_context_cap or args.vllm_single_attempt) and not args.task_model.startswith("vllm/"):
        p.error("--a3-context-cap and --vllm-single-attempt require a vLLM task model")
    if args.a5_phase_caps and (not args.a3_context_cap or args.program != "label_once"
                               or args.explore_rounds != 2 or args.review_rounds or args.adaptive_explore):
        p.error("--a5-phase-caps requires A3, label_once, two legacy explore rounds and no review")
    if args.a6_concise_writer and (not args.a5_phase_caps or args.program_file):
        p.error("--a6-concise-writer requires A5 and cannot be combined with --program-file")
    return args


def run_one(sid: str, rep: int, args, run_dir, *, telemetry: bool = False, question: str | None = None) -> dict:
    lm = make_lm(args.task_model, temperature=args.temperature, max_tokens=args.max_tokens,
                 a3_context_cap=getattr(args, "a3_context_cap", False),
                 vllm_single_attempt=getattr(args, "vllm_single_attempt", False))
    if question is None:
        question = load_scenario(sid).question
    start = time.perf_counter()
    record = {"scenario_id": sid, "rep": rep}
    observer = None
    program = None
    adapter = StaticFirstAdapter()
    try:
        context = {"lm": lm, "adapter": adapter}
        if os.getenv("HPML_CAPTURE_COMPLETIONS") == "1":
            from profiling.wave3_capture import private_observer

            if (args.split != "train" or not os.getenv("HPML_TRAIN_ONLY_MANIFEST")
                    or not args.task_model.startswith("vllm/") or not args.a5_phase_caps
                    or not args.vllm_single_attempt):
                raise ValueError("Completion capture requires a frozen Train-only A5 vLLM run")
            lm.response_observer = private_observer(run_dir, sid, rep)
        if telemetry:
            from profiling.question_metrics import QuestionMetrics

            observer = QuestionMetrics(lm)
            adapter.parse_failures = [0]
            context["callbacks"] = [*dspy.settings.callbacks, observer]
        with dspy.context(**context):
            program = make_program(args)
            pred = program(scenario_id=sid, question=question)
        (run_dir / f"{sid}_r{rep}.json").write_text(prediction_json(pred), encoding="utf-8")
        record |= {"answer": pred.answer,
                   "counted": len(pred.counted_ids) if pred.get("counted_ids_complete", True) else None}
        if "checks" in pred:
            record["checks"] = {k: (len(v) if isinstance(v, list) else v) for k, v in pred.checks.items()}
        if pred.get("aggregation_error"):
            record["error"] = pred.aggregation_error
            record["error_kind"] = "preflight" if pred.aggregation_error in lm.preflight_errors else "aggregation"
    except Exception as exc:  # noqa: BLE001 - one failed scenario must not stop the rest
        record |= {"answer": "", "error": f"{type(exc).__name__}: {exc}", "error_kind": "exception"}
        if isinstance(exc, PreflightError):
            record["error_kind"] = "preflight"
        (run_dir / f"{sid}_r{rep}.error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    record |= {"seconds": round(time.perf_counter() - start, 1), "calls": lm.calls,
               "input_tokens": lm.input_tokens, "output_tokens": lm.output_tokens,
               "cache_read_tokens": lm.cache_read_tokens, "cache_write_tokens": lm.cache_write_tokens}
    if observer is not None:
        record.update(observer.summary())
        record["preflight_errors"] = lm.preflight_errors
        if getattr(args, "a5_phase_caps", False):
            record["a5_compaction_count"] = dict(lm.a5_compaction_count)
            record["adapter_parse_failures"] = adapter.parse_failures[0]
            record["writer_retries"] = max(0, getattr(program, "writer_attempts", 0) - 1)
            record["writer_python_parse_failures"] = getattr(program, "writer_python_parse_failures", 0)
        if args.adaptive_explore:
            record["round2_skipped"] = getattr(program, "round2_skipped", None)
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
             f"{f' (knowledge: {args.direct_knowledge})' if args.program == 'direct' else ''}"
             f"{f', instructions from `{args.program_file}`' if args.program_file else ''}. "
             f"Task model: `{args.task_model}`"
             f"{f'; tags by `{args.tag_model or args.task_model}`' if args.program == 'label_once' or (args.program == 'direct' and args.direct_knowledge == 'tags' and not args.tags_file) else ''}"
             f"{f', term dictionary by `{args.dictionary_model}`' if args.program == 'label_once' and args.dictionary_model else ''}"
             f"{f', tags from `{args.tags_file}`' if args.program in ('label_once', 'direct') and args.tags_file else ''}"
             f"{', scheme example classes' if getattr(args, 'scheme_examples', False) else ''}"
             f"{', tags check' if getattr(args, 'tag_check', False) else ''}"
             f"{', thinking off' if getattr(args, 'reasoning', 'default') == 'off' else ''}"
             f"{', robust code' if getattr(args, 'robust_code', False) else ''}"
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


def main(
    argv: list[str] | None = None,
    *,
    on_complete: Callable[[dict], None] | None = None,
    completed: dict[tuple[str, int], dict] | None = None,
    check_inputs: Callable[[dict], None] | None = None,
) -> None:
    args = _args() if argv is None else _args(argv)
    if args.reasoning == "off":
        os.environ["LM_REASONING"] = "off"  # read by common.lm.make_lm, for every LM this run builds
    split = load_split(args.split)
    ids = args.ids.split(",") if args.ids else split
    outside = [i for i in ids if i not in split]
    if outside:
        raise SystemExit(f"not in the {args.split} split: {outside}")
    run_dir = out_dir() / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    if check_inputs is not None and not args.record_input_digests:
        raise ValueError("input validation requires --record-input-digests")
    input_digests = {}
    frozen_tags = load_tags_file(args.tags_file) if args.record_input_digests and args.tags_file else None
    for sid in ids:  # CouchDB holds one scenario at a time: load serially before running in parallel
        rows = load_records(sid)
        if frozen_tags is not None:
            missing_tags = sum(row["wonum"] not in frozen_tags for row in rows)
            if missing_tags:
                raise ValueError(f"scenario {sid}: frozen tags missing for {missing_tags} work orders")
        if args.record_input_digests:
            payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
            input_digests[sid] = {"work_orders": hashlib.sha256(payload).hexdigest()}
        needs_tags = args.program == "label_once" or (args.program == "direct" and args.direct_knowledge == "tags")
        if needs_tags and not args.tags_file:
            tag_all(sid, args.tag_model or args.task_model)
            if args.dictionary_model and args.program == "label_once":  # build once, before the threads start
                build_dictionary(sid, args.tag_model or args.task_model, args.dictionary_model)

    preloaded_inputs = {}
    if check_inputs is not None:
        for sid in ids:
            scenario = load_scenario(sid, with_answer=True)
            preloaded_inputs[sid] = scenario
            payload = json.dumps([scenario.question, scenario.ground_truth], sort_keys=True).encode()
            input_digests[sid]["question_and_gold"] = hashlib.sha256(payload).hexdigest()
        check_inputs(input_digests)

    tasks = [(sid, rep) for rep in range(args.repeats) for sid in ids]
    prior = completed or {}
    pending = [task for task in tasks if task not in prior]
    on_vllm = args.task_model.startswith("vllm/")
    before = vllm_metrics.snapshot() if on_vllm and pending else None  # server counters, to diff after the run
    started_at = time.time()
    started = time.perf_counter()
    if on_complete is not None and pending:
        checkpoints.atomic_json(run_dir / "batch_start.json", {"started_at": started_at, "server": before})

    server = None
    try:
        with ThreadPoolExecutor(max_workers=args.threads) as pool:
            if on_complete is None:
                records = list(pool.map(lambda t: run_one(t[0], t[1], args, run_dir), tasks))
            else:
                by_task = dict(prior)
                futures = {}
                try:
                    for task in pending:
                        scenario = preloaded_inputs.get(task[0])
                        question = scenario.question if scenario is not None else None
                        futures[pool.submit(run_one, *task, args, run_dir, telemetry=True, question=question)] = task
                    for future in as_completed(futures):
                        record = future.result()
                        on_complete(record)
                        by_task[futures[future]] = record
                except BaseException:
                    pool.shutdown(wait=False, cancel_futures=True)
                    raise
                records = [by_task[task] for task in tasks]
    finally:
        timing = {"seconds": time.perf_counter() - started, "started_at": started_at, "ended_at": time.time()}
        if on_complete is not None:
            checkpoints.atomic_json(run_dir / "batch_timing.json", timing)
            if before is not None:
                try:
                    server = vllm_metrics.terminal_diff(before, vllm_metrics.snapshot())
                except (OSError, ValueError) as exc:
                    print(f"Final vLLM metrics unavailable for this session: {exc}")
                else:
                    checkpoints.atomic_json(run_dir / "vllm_metrics.json", server)
    if on_complete is None and before is not None:
        server = vllm_metrics.diff(before, vllm_metrics.snapshot())
        (run_dir / "vllm_metrics.json").write_text(json.dumps(server, indent=1), encoding="utf-8")

    golds = [preloaded_inputs[r["scenario_id"]].ground_truth if check_inputs is not None
             else load_scenario(r["scenario_id"], with_answer=True).ground_truth for r in records]
    if args.record_input_digests and check_inputs is None:
        for record, gold in zip(records, golds):
            sid = record["scenario_id"]
            payload = json.dumps([load_scenario(sid).question, gold], sort_keys=True).encode()
            input_digests[sid]["question_and_gold"] = hashlib.sha256(payload).hexdigest()
    if args.record_input_digests:
        (run_dir / "input_digests.json").write_text(json.dumps(input_digests, indent=2), encoding="utf-8")
    for r, official in zip(records, official_scores([(g, r["answer"]) for g, r in zip(golds, records)])):
        s = summarize(official)
        r |= {k: s[k] for k in ("strict", "closeness", "within_1")} | {"keys": s["keys"]}

    with (run_dir / "summary.jsonl").open("a" if on_complete is None else "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    text = report(records, baseline_for(args.baseline_model), args)
    if server:
        text += "\n" + vllm_metrics.summary_line(server) + "\n"
    (run_dir / "REPORT.md").write_text(text, encoding="utf-8")
    if on_complete is None:
        (run_dir / "batch_timing.json").write_text(json.dumps(timing), encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
