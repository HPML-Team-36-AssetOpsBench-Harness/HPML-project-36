"""Offline tests for tagging validation and the label-once program (no network, no data)."""

import types

from harness import label_once as lo
from harness.tagging import _canon, _canon_object, classify, parse_note

CLASSES = {"GuidingObject", "GuidingObject / MechanicalEnergyGuidingObject", "DrivingObject / CombustionEngine",
           "GeneratingObject / LiquidFlowGeneratingObject"}


def test_canon():
    assert _canon("Activity / MaintenanceActivity / Replace", ["Replace", "Repair"]) == "Replace"
    assert _canon("failedstate", ["DegradedState", "FailedState"]) == "FailedState"
    assert _canon("Broken", ["FailedState"]) is None
    assert _canon_object("PhysicalObject/GuidingObject/MechanicalEnergyGuidingObject", CLASSES) == \
        "GuidingObject / MechanicalEnergyGuidingObject"
    assert _canon_object("CombustionEngine", CLASSES) == "DrivingObject / CombustionEngine"
    assert _canon_object("PhysicalObject", CLASSES) == "PhysicalObject"
    assert _canon_object("Spaceship", CLASSES) is None


def test_classify():
    assert classify("State / UndesirableState / FailedState", CLASSES) == ("states", "FailedState")
    assert classify("FailedState", CLASSES) == ("states", "FailedState")
    assert classify("Process / UndesirableProcess", CLASSES) == ("processes", "UndesirableProcess")
    assert classify("Activity / MaintenanceActivity / Replace", CLASSES) == ("activities", "Replace")
    assert classify("Property", CLASSES) == ("properties", "Property")
    assert classify("PhysicalObject / DrivingObject / CombustionEngine", CLASSES) == \
        ("objects", "DrivingObject / CombustionEngine")
    assert classify("PhysicalObject", CLASSES) == ("objects", "PhysicalObject")
    assert classify("State / Broken", CLASSES) is None


def test_parse_note_entities_and_relations():
    item = {"entities": [["replace", "Activity / MaintenanceActivity / Replace"], ["broken", "FailedState"],
                         ["pump", "PhysicalObject / GeneratingObject / LiquidFlowGeneratingObject"]],
            "relations": [[0, "hasParticipant/hasPatient", 2], [1, "hasPatient", 2]]}
    t = parse_note(item, CLASSES)
    assert t["activities"] == [{"text": "replace", "class": "Replace", "i": 0}]
    assert t["states"] == [{"text": "broken", "class": "FailedState", "i": 1}]
    assert [(r["type"], r["head"]["text"], r["tail"]["class"]) for r in t["relations"]] == [
        ("hasPatient", "replace", "GeneratingObject / LiquidFlowGeneratingObject"),
        ("hasPatient", "broken", "GeneratingObject / LiquidFlowGeneratingObject")]


def test_parse_note_strict_and_lenient():
    item = {"entities": [["engine", "CombustionEngine"], ["x", "Spaceship"], ["seized", "FailedState"]],
            "relations": [[2, "hasPatient", 0], [2, "hasPatient", 1], [0, "likes", 2]]}
    assert parse_note(item, CLASSES) is None
    t = parse_note(item, CLASSES, lenient=True)
    assert t["objects"] == [{"text": "engine", "class": "DrivingObject / CombustionEngine", "i": 0}]
    assert [(r["head"]["text"], r["tail"]["text"]) for r in t["relations"]] == [("seized", "engine")]


def _records():
    return [{"wonum": f"WO{i}", "description": d, "assetnum": None, "location": "L", "status": "S",
             "worktype": "CM", "wopriority": 2} for i, d in enumerate(["engine seized", "belt worn", "replace filter"])]


def _tags():
    empty = {k: [] for k in ("objects", "activities", "states", "processes", "properties")}
    return {
        "WO0": {**empty, "objects": [{"text": "engine", "class": "DrivingObject / CombustionEngine"}],
                "states": [{"text": "seized", "class": "FailedState"}]},
        "WO1": {**empty, "states": [{"text": "worn", "class": "DegradedState"}]},
    }


def test_build_rows_and_describe():
    rows = lo.build_rows(_records(), _tags())
    assert [r["tagged"] for r in rows] == [True, True, False]
    assert rows[2]["states"] == []
    text = lo.describe(rows)
    assert "FailedState (1)" in text and "DegradedState (1)" in text


def test_forward_counts_with_generated_code(monkeypatch):
    monkeypatch.setattr(lo, "load_records", lambda sid: _records())
    monkeypatch.setattr(lo, "tag_all", lambda sid, model: _tags())
    monkeypatch.setattr(lo, "load_reference", lambda: "ref")
    code = ("```python\ndef aggregate(rows):\n"
            "    hit = [r['id'] for r in rows if any(s['class'] == 'FailedState' for s in r['states'])]\n"
            "    return {'answer': len(hit), 'counted_ids': hit}\n```")
    p = lo.LabelOnceProgram(tag_model="m")
    p.write_code = lambda **_: types.SimpleNamespace(aggregation_code=code)
    p.instruction_hash = lambda: "h"
    pred = p(scenario_id="x", question="How many failed?")
    assert pred.answer == "1"
    assert pred.counted_ids == ["WO0"]
    assert pred.counted_profile["states"] == [("FailedState", 1)]
    assert pred.aggregation_error == ""


def test_forward_retries_broken_code(monkeypatch):
    monkeypatch.setattr(lo, "load_records", lambda sid: _records())
    monkeypatch.setattr(lo, "tag_all", lambda sid, model: _tags())
    monkeypatch.setattr(lo, "load_reference", lambda: "ref")
    attempts = iter(["import os\ndef aggregate(rows): return {}",
                     "def aggregate(rows):\n    return {'answer': len(rows), 'counted_ids': []}\n"])
    errors = []

    def write_code(previous_error, **_):
        errors.append(previous_error)
        return types.SimpleNamespace(aggregation_code=next(attempts))

    p = lo.LabelOnceProgram(tag_model="m")
    p.write_code = write_code
    p.instruction_hash = lambda: "h"
    assert p(scenario_id="x", question="q").answer == "3"
    assert errors[0] == "" and "import not allowed" in errors[1]


def test_run_explore_prints_and_reports_errors():
    from harness.aggregate import run_explore

    rows = [{"id": "a", "text": "engine seized"}, {"id": "b", "text": "belt worn"}]
    assert run_explore("print(len(rows))", rows).strip() == "2"
    assert run_explore("```python\nprint(rows[0]['text'])\n```", rows).strip() == "engine seized"
    assert run_explore("print(1/0)", rows).startswith("ERROR: ZeroDivisionError")
    assert run_explore("import os\nprint(1)", rows).startswith("ERROR: import not allowed")
    assert "truncated" in run_explore("print('x' * 5000)", rows)


def test_forward_with_exploration(monkeypatch):
    monkeypatch.setattr(lo, "load_records", lambda sid: _records())
    monkeypatch.setattr(lo, "tag_all", lambda sid, model: _tags())
    monkeypatch.setattr(lo, "load_reference", lambda: "ref")
    snippets = iter(["print(sum(1 for r in rows if r['states']))", ""])
    seen = {}

    def write_code(findings, **_):
        seen["findings"] = findings
        return types.SimpleNamespace(aggregation_code="def aggregate(rows):\n    return {'answer': 7, 'counted_ids': []}\n")

    p = lo.LabelOnceProgram(tag_model="m", explore_rounds=3)
    p.explore = lambda **_: types.SimpleNamespace(exploration_code=next(snippets))
    p.write_code = write_code
    p.instruction_hash = lambda: "h"
    assert p(scenario_id="x", question="q").answer == "7"
    assert "### Output 1\n2" in seen["findings"] and "Snippet 2" not in seen["findings"]


def test_forward_retries_unparseable_response(monkeypatch):
    from dspy.utils.exceptions import AdapterParseError

    monkeypatch.setattr(lo, "load_records", lambda sid: _records())
    monkeypatch.setattr(lo, "tag_all", lambda sid, model: _tags())
    monkeypatch.setattr(lo, "load_reference", lambda: "ref")
    calls = []

    def write_code(previous_error, **_):
        calls.append(previous_error)
        if len(calls) == 1:
            raise AdapterParseError(adapter_name="ChatAdapter", signature=lo.WriteCountingCode, lm_response="",
                                    message="The LM returned an empty or null response.")
        return types.SimpleNamespace(aggregation_code="def aggregate(rows):\n    return {'answer': 5, 'counted_ids': []}\n")

    p = lo.LabelOnceProgram(tag_model="m")
    p.write_code = write_code
    p.instruction_hash = lambda: "h"
    assert p(scenario_id="x", question="q").answer == "5"
    assert len(calls) == 2 and "could not be parsed" in calls[1]
