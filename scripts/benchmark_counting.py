"""Compare label-once settings on generated work orders without private data."""

from __future__ import annotations

import argparse
import json
import platform
import random
import time
from collections import Counter
from pathlib import Path
from statistics import median
from unittest.mock import patch

import dspy

from common.adapter import StaticFirstAdapter
from common.lm import make_lm
from evaluation.aob_scorer import official_scores
from evaluation.score import summarize
from harness.aggregate import run_code
from harness.count_plan import execute_count_plan
from harness.label_once import LabelOnceProgram, build_rows
from harness.records import load_records


SETTING = {
    "reference": {"explore_rounds": 2},
    "one-explore": {"explore_rounds": 1},
    "no-explore": {},
    "focused": {"focused_examples": True},
    "direct": {"direct_code": True},
    "focused-direct": {"focused_examples": True, "direct_code": True},
    "structured": {"structured_count": True},
}


def fixture(seed: int):
    rng = random.Random(seed)
    rows, tags = [], {}
    object_classes = {"pump": "GeneratingObject / LiquidFlowGeneratingObject",
                      "valve": "GuidingObject / MaterialGuidingObject"}
    phrase = {"FailedState": "inoperable", "DegradedState": "worn", "": "normal"}
    for index in range(48):
        device = rng.choice(list(object_classes))
        state = rng.choice(list(phrase))
        area = rng.choice(["North", "South"])
        status = rng.choice(["COMP", "APPR", "INPRG"])
        record_id = f"DEMO{index:03d}"
        obj = {"text": device, "class": object_classes[device], "i": 0}
        condition = {"text": phrase[state], "class": state, "i": 1}
        text = f"{device} is {phrase[state]}; inspection logged"
        rows.append(dict(wonum=record_id, description=text, assetnum=device, location=area, status=status,
                         worktype="CM", wopriority=rng.choice([1, 2, 3])))
        tags[record_id] = dict(objects=[obj], states=[condition] if state else [],
                              relations=[{"type": "hasPatient", "head": {**condition, "kind": "states"},
                                          "tail": {**obj, "kind": "objects"}}] if state else [])
    return rows, tags


def items(rows, tags):
    def count(*, device=None, area=None, status=None, state=None, priority=None):
        return sum(
            (device is None or r["assetnum"] == device)
            and (area is None or r["location"] == area)
            and (status is None or r["status"] == status)
            and (priority is None or r["wopriority"] == priority)
            and (state is None or any(t["class"] == state for t in tags[r["wonum"]]["states"]))
            for r in rows
        )

    failed, degraded = "FailedState", "DegradedState"
    return [
        ("How many work orders report a failed pump? Give a single integer.", count(device="pump", state=failed)),
        ("How many completed work orders mention a valve that has degraded? Give a single integer.",
         count(device="valve", status="COMP", state=degraded)),
        ('Count work orders affecting failed objects in each location. Use keys "North" and "South".',
         {area: count(area=area, state=failed) for area in ("North", "South")}),
        ("How many priority 1 work orders report degradation in North? Give a single integer.",
         count(area="North", priority=1, state=degraded)),
        ('Return the number of failed valves under "Failed" and of degraded valves under "Degraded".',
         {"Failed": count(device="valve", state=failed), "Degraded": count(device="valve", state=degraded)}),
        ('Count work orders in progress for failed equipment. Group by device using keys "pump" and "valve".',
         {device: count(device=device, status="INPRG", state=failed) for device in ("pump", "valve")}),
        ("How many priority 5 work orders report a failed object? Give a single integer.",
         count(priority=5, state=failed)),
        ("How many approved work orders describe an inoperable object in South? Give a single integer.",
         count(area="South", status="APPR", state=failed)),
    ]


def synthetic_kernel():
    source, tags = fixture(1729)
    base = build_rows(source, tags)
    rows = [dict(base[i % len(base)], id=f"W{i}") for i in range(1076)]
    plan = {"groups": [{"key": location, "where": {"location": location, "states": "FailedState"}}
                       for location in ("North", "South")]}
    code = """def aggregate(rows):
    groups = {}
    selected = []
    for location in ('North', 'South'):
        ids = dict.fromkeys(r['id'] for r in rows if r['location'] == location
                            and any(t['class'] == 'FailedState' for t in r['states']))
        groups[location] = len(ids)
        selected.extend(ids)
    return {'answer': groups, 'counted_ids': selected}
"""
    return rows, plan, code


def scenario_kernel(scenario_id: str):
    rows = build_rows(load_records(scenario_id), {})
    field = "assetnum"
    values = [value for value, _ in Counter(row[field] for row in rows if row[field] is not None).most_common(2)]
    if len(values) < 2:
        raise ValueError("aggregation comparison needs at least two asset numbers")
    plan = {"groups": [{"key": f"group{i}", "where": {field: value}}
                       for i, value in enumerate(values)]}
    code = f"""def aggregate(rows):
    groups = {{}}
    selected = []
    for i, value in {list(enumerate(values))!r}:
        ids = dict.fromkeys(row['id'] for row in rows if row[{field!r}] == value)
        groups['group'+str(i)] = len(ids)
        selected.extend(ids)
    return {{'answer': groups, 'counted_ids': selected}}
"""
    return rows, plan, code


def benchmark_kernel(scenario_id: str | None = None):
    rows, plan, code = scenario_kernel(scenario_id) if scenario_id else synthetic_kernel()
    structured, baseline = execute_count_plan(plan, rows), run_code(code, rows)
    assert all(structured[key] == baseline[key] for key in ("answer", "counted_ids"))
    methods = {"plan": lambda: execute_count_plan(plan, rows), "subprocess": lambda: run_code(code, rows)}
    samples = {name: [] for name in methods}
    for iteration in range(32):
        for name in (list(methods) if iteration % 2 else reversed(methods)):
            start = time.perf_counter()
            methods[name]()
            if iteration >= 2:
                samples[name].append(1000 * (time.perf_counter() - start))
    for name, values in samples.items():
        print(json.dumps(dict(method=name, rows=len(rows), repeats=len(values), median_ms=round(median(values), 3),
                              p95_ms=round(sorted(values)[28], 3), python=platform.python_version(),
                              system=platform.system(), processor=platform.processor())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--kernel", action="store_true", help="time local aggregation on synthetic records")
    mode.add_argument("--kernel-scenario", help="time local aggregation on a scenario snapshot without a model call")
    parser.add_argument("--model")
    parser.add_argument("--settings", nargs="+", choices=SETTING)
    parser.add_argument("--seed", type=int, default=1729, help="seed for the generated records and run order")
    parser.add_argument("--cases", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--first-case", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.kernel or args.kernel_scenario:
        benchmark_kernel(args.kernel_scenario)
        return
    if not (args.model and args.settings and args.output):
        parser.error("--model, --settings and --output are required for model comparisons")
    rows, tags = fixture(args.seed)
    tasks = items(rows, tags)
    if not 1 <= args.first_case <= len(tasks) - args.cases + 1:
        parser.error("the requested case range is outside the fixture")
    rng = random.Random(args.seed)
    with args.output.open("x", encoding="utf-8") as output:
        for idx, (question, answer) in enumerate(tasks[args.first_case - 1:][:args.cases], args.first_case):
            settings = list(args.settings)
            rng.shuffle(settings)
            for setting in settings:
                start = time.perf_counter()
                model = make_lm(args.model, temperature=0.3, max_tokens=4096)
                try:
                    with (patch("harness.label_once.load_records", return_value=rows),
                          patch("harness.label_once.tag_all", return_value=tags),
                          dspy.context(lm=model, adapter=StaticFirstAdapter())):
                        prediction = LabelOnceProgram(
                            tag_model="fixture", exact_samples=True, helpers=True, literal_check=True,
                            robust_code=True, tag_check=True, **SETTING[setting],
                        )(scenario_id="synthetic", question=question)
                    seconds = time.perf_counter() - start
                    score = summarize(official_scores([(json.dumps(answer), prediction.answer)])[0])
                    result = {name: score[name] for name in ("strict", "closeness", "within_1")}
                    if prediction.aggregation_error:
                        result["error"] = "aggregation"
                    if setting == "structured":
                        result["used_plan"] = bool(prediction.get("count_plan"))
                except Exception as error:
                    seconds = time.perf_counter() - start
                    result = {"error": type(error).__name__, "strict": False, "closeness": 0}
                record = dict(seed=args.seed, case=idx, setting=setting, seconds=round(seconds, 3),
                              calls=model.calls, input_tokens=model.input_tokens,
                              output_tokens=model.output_tokens, **result)
                output.write(json.dumps(record) + "\n")
                output.flush()
                print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
