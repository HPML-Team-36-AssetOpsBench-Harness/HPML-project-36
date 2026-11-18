"""Offline tests for the label-and-count harness (no network, no scenario data)."""

import json
import types

import pytest

from harness import program as prog
from harness.aggregate import AggregationError, answer_text, check_code, run_code
from harness.records import load_records

# ── aggregation code ──


def test_check_code_rejects_imports_and_dunders():
    with pytest.raises(AggregationError):
        check_code("import os\ndef aggregate(rows): return {}")
    with pytest.raises(AggregationError):
        check_code("def aggregate(rows): return open('x')")
    with pytest.raises(AggregationError):
        check_code("def aggregate(rows): return rows.__class__")
    with pytest.raises(AggregationError):
        check_code("def other(rows): return {}")
    check_code("import collections\ndef aggregate(rows): return {'answer': 1, 'counted_ids': []}")


def test_run_code_counts():
    rows = [{"id": "a", "state": "failed"}, {"id": "b", "state": "worn"}, {"id": "c", "state": "failed"}]
    code = ("def aggregate(rows):\n"
            "    hit = [r['id'] for r in rows if r['state'] == 'failed']\n"
            "    return {'answer': len(hit), 'counted_ids': hit}\n")
    assert run_code(code, rows) == {"answer": 2, "counted_ids": ["a", "c"]}


def test_run_code_strips_markdown_fence():
    code = "```python\ndef aggregate(rows):\n    return {'answer': len(rows), 'counted_ids': []}\n```"
    check_code(code)
    assert run_code(code, [{"id": "a"}, {"id": "b"}])["answer"] == 2


@pytest.mark.parametrize("fields", [
    {}, {"counted_ids": None}, {"counted_ids": ""}, {"counted_ids": False},
    {"counted_ids": 0}, {"counted_ids": {}}, {"counted_ids": [["WO0"]]},
    {"counted_ids": [{"id": "WO0"}]},
])
def test_run_code_rejects_malformed_counted_ids(fields):
    result = {"answer": 0, **fields}
    code = f"def aggregate(rows): return {result!r}"
    with pytest.raises(AggregationError, match="counted_ids"):
        run_code(code, [{"id": "WO0"}])


def test_run_code_errors():
    with pytest.raises(AggregationError):
        run_code("def aggregate(rows):\n    return 1/0\n", [{"id": "a"}])
    with pytest.raises(AggregationError):
        run_code("def aggregate(rows):\n    return {'answer': 1, 'counted_ids': ['zzz']}\n", [{"id": "a"}])


def test_answer_text():
    assert answer_text(3) == "3"
    assert answer_text(3.0) == "3"
    assert answer_text(13.4) == "13.4"
    assert answer_text({"a": 1}) == '{"a": 1}'
    assert answer_text(" 7 ") == "7"


# ── spec validation and labeling ──


def _spec(fields, code="def aggregate(rows):\n    return {'answer': 0, 'counted_ids': []}\n"):
    return types.SimpleNamespace(label_fields=fields, labeling_guide="g", aggregation_code=code)


def test_validate_spec():
    ok = [{"name": "state", "description": "d", "values": ["failed", "worn", "none"]}]
    assert prog.validate_spec(_spec(ok))[0]["name"] == "state"
    with pytest.raises(prog.SpecError):
        prog.validate_spec(_spec([]))
    with pytest.raises(prog.SpecError):
        prog.validate_spec(_spec([{"name": "text", "description": "d", "values": ["a", "b"]}]))
    with pytest.raises(prog.SpecError):
        prog.validate_spec(_spec([{"name": "state", "description": "d", "values": ["a"]}]))
    with pytest.raises(prog.SpecError):
        prog.validate_spec(_spec(ok, code="import os\ndef aggregate(rows): pass"))


class FakeLabel:
    """Stands in for dspy.Predict(LabelNotes). Skips note 2 on the first call."""

    def __init__(self):
        self.calls = 0

    def __call__(self, notes, **_):
        self.calls += 1
        out = []
        for line in notes.splitlines():
            n, text = line.split("\t")
            if self.calls == 1 and n == "2":
                continue
            out.append({"n": int(n), "state": "Failed" if "broken" in text else "worn"})
        out.append({"n": 99, "state": "worn"})  # not in the batch: ignored
        return types.SimpleNamespace(note_labels=out)


def test_label_all_batches_and_reasks():
    p = prog.LabelCountProgram(batch_size=2)
    p.label = FakeLabel()
    fields = [{"name": "state", "description": "d", "values": ["failed", "worn"]}]
    notes = [(1, "pump broken"), (2, "belt worn"), (3, "hose broken")]
    labels, checks = p._label_all("g", fields, "ref", notes)
    assert labels == {1: {"state": "failed"}, 2: {"state": "worn"}, 3: {"state": "failed"}}
    assert checks == {"reasked": 1, "unlabeled": 0}
    assert p.label.calls == 3  # two batches, one re-ask


def test_forward_end_to_end(monkeypatch):
    records = [{"wonum": f"WO{i}", "description": d, "assetnum": None, "location": "L", "status": "S",
                "worktype": "CM", "wopriority": 2} for i, d in enumerate(["pump broken", "belt worn", "hose broken"])]
    monkeypatch.setattr(prog, "load_records", lambda sid: records)
    fields = [{"name": "state", "description": "d", "values": ["failed", "worn"]}]
    code = ("def aggregate(rows):\n"
            "    hit = [r['id'] for r in rows if r['state'] == 'failed']\n"
            "    return {'answer': len(hit), 'counted_ids': hit}\n")
    p = prog.LabelCountProgram(batch_size=2)
    p.interpret = lambda **_: _spec(fields, code)
    p.label = FakeLabel()
    pred = p(scenario_id="x", question="How many failed?")
    assert pred.answer == "2"
    assert pred.counted_ids == ["WO0", "WO2"]
    assert pred.checks["missing"] == [] and pred.checks["aggregation_error"] == ""
    assert json.loads(prog.prediction_to_json(pred))["answer"] == "2"


def test_records_cache(monkeypatch, tmp_path):
    from harness import records as rec

    monkeypatch.setattr(rec, "out_dir", lambda: tmp_path)
    monkeypatch.setattr(rec, "load_scenario", lambda sid: types.SimpleNamespace(manifest_text="m"))
    calls = []

    def fake_fetch(sid):
        calls.append(sid)
        return [{"wonum": "WO1", "description": "x"}]

    assert load_records("1", fetch=fake_fetch) == [{"wonum": "WO1", "description": "x"}]
    assert load_records("2", fetch=fake_fetch) == [{"wonum": "WO1", "description": "x"}]
    assert calls == ["1"]
