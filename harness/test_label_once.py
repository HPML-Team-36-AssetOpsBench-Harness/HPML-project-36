"""Offline tests for tagging validation and the label-once program (no network, no data)."""

import json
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


def test_parse_note_accepts_object_shapes():
    """Small models write entities and relations as objects; they parse like the list form."""
    item = {"entities": [{"text": "replace", "class": "Activity / MaintenanceActivity / Replace"},
                         ["engine", "CombustionEngine"]],
            "relations": [{"head_index": 0, "relation": "hasParticipant/hasPatient", "tail_index": 1}]}
    t = parse_note(item, CLASSES)
    assert t["activities"] == [{"text": "replace", "class": "Replace", "i": 0}]
    assert [(r["type"], r["head"]["text"], r["tail"]["text"]) for r in t["relations"]] == [
        ("hasPatient", "replace", "engine")]
    bad = {"entities": [["engine", "CombustionEngine"]], "relations": [{"head_index": 0, "relation": "atLocation",
                                                                        "tail_index": 0}]}
    assert parse_note(bad, CLASSES) is None
    assert parse_note(bad, CLASSES, lenient=True)["relations"] == []


def test_tag_batch_keeps_a_lenient_fallback():
    """A note that fails the strict check (a bare-string entity) is not returned, but its usable
    part goes to the fallback; a strictly valid note is returned as usual."""
    from harness.tagging import _tag_batch
    items = [{"n": 1, "entities": ["WO123", ["engine", "CombustionEngine"]], "relations": []},
             {"n": 2, "entities": [["seized", "FailedState"]], "relations": []}]
    predict = lambda **kw: types.SimpleNamespace(note_tags=items)  # noqa: E731
    fallback = {}
    got = _tag_batch(predict, None, "ref", "guide", CLASSES, [(1, "a"), (2, "b")], fallback=fallback)
    assert list(got) == [2]
    assert fallback[1]["objects"] == [{"text": "engine", "class": "DrivingObject / CombustionEngine", "i": 1}]


def test_worked_examples_pick_is_leave_one_out():
    from harness.examples import examples_text, pick
    code = "def aggregate(rows):\n    return {}"
    pool = (("1", "How many pumps were replaced?", code),
            ("2", "How many pumps leaked?", code),
            ("3", "Which belts were worn?", code))
    chosen = pick("How many pumps were replaced last year?", pool, 2, exclude="1", stop={"how", "many", "were"})
    assert [sid for sid, _, _ in chosen] == ["2", "3"]
    assert "### Example 1" in examples_text(chosen) and "pumps leaked" in examples_text(chosen)
    assert examples_text([]) == ""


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


def test_describe_exact_samples_shows_real_rows():
    tags = _tags()
    seized, engine = {"i": 1, "kind": "states", "text": "seized", "class": "FailedState"}, \
        {"i": 0, "kind": "objects", "text": "engine", "class": "DrivingObject / CombustionEngine"}
    tags["WO0"]["relations"] = [{"type": "hasPatient", "head": seized, "tail": engine}]
    rows = lo.build_rows(_records(), tags)
    text = lo.describe(rows, exact=True)
    sample = json.loads(text.split("every row has these keys):\n", 1)[1].splitlines()[0])
    assert sample == rows[0] and sample["relations"][0]["head"]["text"] == "seized"
    assert "-hasPatient->" not in text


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


# ── self-checks ──


def _rows_unserviceable():
    def row(i, text, states):
        return {"id": f"WO{i}", "text": text, "objects": [], "activities": [], "states": states,
                "processes": [], "properties": [], "relations": [], "tagged": True}
    return [row(0, "chain guide unserviceable", [{"text": "unserviceable", "class": "FailedState", "i": 1}]),
            row(1, "air horn unserviceable", [{"text": "unserviceable", "class": "FailedState", "i": 1}]),
            row(2, "repair worn filter", [{"text": "worn", "class": "DegradedState", "i": 1}]),
            row(3, "replace pump", [])]


def test_term_tags_flags_question_vs_tag_conflict():
    q = "Count records that mention wear. Treat wear as worn, loose or unserviceable. Return only one integer."
    report = lo.term_tags(q, _rows_unserviceable())
    assert "- 'unserviceable': in 2 notes; tagged as state FailedState (2)" in report
    assert "- 'worn': in 1 notes; tagged as state DegradedState (1)" in report
    assert "'loose'" not in report  # not in any note
    assert "'count'" not in report and "'integer'" not in report  # format words are skipped


def test_format_issues():
    q_int = "Return only the final count as a single integer."
    assert lo.format_issues(q_int, 5) == []
    assert lo.format_issues(q_int, "5") == []
    assert any("single number" in i for i in lo.format_issues(q_int, {"a": 1}))
    q_keys = 'Use only these keys: "Failed/broken", "Worn/degraded". Return a JSON object.'
    assert lo.format_issues(q_keys, {"Failed/broken": 1, "Worn/degraded": 2}) == []
    # The official scorer matches keys case-sensitively, so a case difference is flagged.
    assert lo.format_issues(q_keys, {"Failed/broken": 1, "worn/degraded": 2}) == [
        "Use the key names exactly as the question writes them: ['Worn/degraded'] (the answer has ['worn/degraded'])."]
    assert any("not among the labels" in i for i in lo.format_issues(q_keys, {"Broken": 1}))
    q_list = 'Group into "Lines & drives" and "Engines & motors". Return a list of tuples.'
    assert lo.format_issues(q_list, "[('Lines & drives', 3), ('Pumps', 1)]") == \
        ["These answer keys are not among the labels the question lists: ['Pumps']"]
    assert "The answer is empty." in lo.format_issues("How many?", "")


def test_apply_corrections():
    rows = _rows_unserviceable()
    new_rows, applied = lo.apply_corrections(
        rows, [{"id": "WO3", "entities": [["pump", "PhysicalObject"], ["replace", "Replace"]],
                "relations": [[1, "hasPatient", 0]]},
               {"id": "nope", "entities": []}, "junk"], classes=set())
    assert applied == ["WO3"]
    assert new_rows[3]["activities"] == [{"text": "replace", "class": "Replace", "i": 1}]
    assert new_rows[3]["relations"][0]["tail"]["text"] == "pump" and new_rows[3]["corrected"]
    assert rows[3]["activities"] == []  # original rows untouched


def _patch_data(monkeypatch, rows_records, tags):
    monkeypatch.setattr(lo, "load_records", lambda sid: rows_records)
    monkeypatch.setattr(lo, "tag_all", lambda sid, model: tags)
    monkeypatch.setattr(lo, "load_reference", lambda: "ref")


COUNT_FAILED = ("def aggregate(rows):\n"
                "    hit = [r['id'] for r in rows if any(s['class'] == 'FailedState' for s in r['states'])]\n"
                "    return {'answer': len(hit), 'counted_ids': hit}\n")


def test_forward_review_repairs_a_missed_tag(monkeypatch):
    _patch_data(monkeypatch, _records(), _tags())  # WO0 failed, WO1 worn, WO2 untagged "replace filter"
    p = lo.LabelOnceProgram(tag_model="m", review_rounds=2)
    p.write_code = lambda **_: types.SimpleNamespace(aggregation_code=COUNT_FAILED)
    checks, revisions = [], iter([
        types.SimpleNamespace(tag_corrections=[{"id": "WO2", "entities": [["filter", "PhysicalObject"],
                                                                          ["blocked", "FailedState"]],
                                                "relations": [[1, "hasPatient", 0]]}], revised_code=""),
        types.SimpleNamespace(tag_corrections=[], revised_code="")])

    def check(**kw):
        checks.append(kw["answer_summary"])
        return types.SimpleNamespace(check_code="print(len(counted), sorted(counted))")

    p.check = check
    p.revise = lambda **kw: next(revisions)
    p.instruction_hash = lambda: "h"
    pred = p(scenario_id="x", question="How many failed? Return only one integer.")
    assert pred.answer == "2" and pred.counted_ids == ["WO0", "WO2"]
    assert pred.review[0]["corrected_ids"] == ["WO2"] and pred.review[0]["answer_after"] == "2"
    assert pred.review[0]["check_output"].strip() == "1 ['WO0']"
    assert pred.review[1]["verdict"] == "ok" and "Rows counted: 2" in checks[1]


def test_forward_review_keeps_answer_when_revised_code_breaks(monkeypatch):
    _patch_data(monkeypatch, _records(), _tags())
    p = lo.LabelOnceProgram(tag_model="m", review_rounds=1)
    p.write_code = lambda **_: types.SimpleNamespace(aggregation_code=COUNT_FAILED)
    p.check = lambda **_: types.SimpleNamespace(check_code="print(1)")
    p.revise = lambda **_: types.SimpleNamespace(tag_corrections=[], revised_code="def aggregate(rows):\n    return 1/0\n")
    p.instruction_hash = lambda: "h"
    pred = p(scenario_id="x", question="How many failed? Return only one integer.")
    assert pred.answer == "1"
    assert "error" in pred.review[0]


def test_forward_retries_when_integer_asked(monkeypatch):
    _patch_data(monkeypatch, _records(), _tags())
    answers = iter(["def aggregate(rows):\n    return {'answer': {'failed': 1}, 'counted_ids': []}\n", COUNT_FAILED])
    errors = []

    def write_code(previous_error, **_):
        errors.append(previous_error)
        return types.SimpleNamespace(aggregation_code=next(answers))

    p = lo.LabelOnceProgram(tag_model="m")
    p.write_code = write_code
    p.instruction_hash = lambda: "h"
    pred = p(scenario_id="x", question="How many failed? Return only one integer.")
    assert pred.answer == "1" and pred.format_issues == []
    assert "format does not match" in errors[1]


def test_format_flags_keys_that_differ_from_the_question_only_in_case():
    from harness.label_once import EXACT_KEYS, format_issues

    q = 'Classify each note into one action type: "adjust" or "replace". Return a JSON object.'
    assert any(EXACT_KEYS in i for i in format_issues(q, '{"Adjust": 1, "replace": 2}'))
    assert not any(EXACT_KEYS in i for i in format_issues(q, '{"adjust": 1, "replace": 2}'))


def test_uses_tags():
    assert lo.uses_tags(COUNT_FAILED)
    assert lo.uses_tags("def aggregate(rows):\n    return {'answer': len([x for r in rows for x in r['relations']]),"
                        " 'counted_ids': []}\n")
    text_only = ("def aggregate(rows):\n    hit = [r['id'] for r in rows if 'broken' in r['text']]\n"
                 "    return {'answer': len(hit), 'counted_ids': hit}\n")
    assert not lo.uses_tags(text_only)
    assert not lo.uses_tags("def aggregate(rows):\n    return {'answer': sum('tank' in o['text'] for r in rows"
                            " for o in r['objects']), 'counted_ids': []}\n")
    assert lo.uses_tags("def aggregate(rows) return")  # syntax errors are left to the other checks


def test_forward_tag_check_reasks_keyword_only_code(monkeypatch):
    _patch_data(monkeypatch, _records(), _tags())
    text_only = ("def aggregate(rows):\n    hit = [r['id'] for r in rows]\n"
                 "    return {'answer': len(hit), 'counted_ids': hit}\n")
    errors = []

    def program(tag_check, codes):
        it = iter(codes)

        def write_code(previous_error, **_):
            errors.append(previous_error)
            return types.SimpleNamespace(aggregation_code=next(it))

        p = lo.LabelOnceProgram(tag_model="m", tag_check=tag_check)
        p.write_code = write_code
        p.instruction_hash = lambda: "h"
        return p

    pred = program(True, [text_only, COUNT_FAILED])(scenario_id="x", question="How many failed?")
    assert pred.answer == "1" and pred.first_answer == "3" and pred.reasks == ["tags"]
    assert errors[-1] == lo.IGNORES_TAGS
    # the new code must read the tags, or the first code is kept
    pred = program(True, [text_only, text_only])(scenario_id="x", question="How many failed?")
    assert pred.answer == "3" and pred.reasks == ["tags (kept first code)"]
    # off by default: no second request
    errors.clear()
    pred = program(False, [text_only])(scenario_id="x", question="How many failed?")
    assert pred.answer == "3" and pred.reasks == [] and len(errors) == 1


def test_forward_repairs_missing_counted_ids(monkeypatch):
    _patch_data(monkeypatch, _records(), _tags())
    codes = iter(["def aggregate(rows): return {'answer': 1}", COUNT_FAILED])
    errors = []

    def write_code(previous_error, **_):
        errors.append(previous_error)
        return types.SimpleNamespace(aggregation_code=next(codes))

    program = lo.LabelOnceProgram(tag_model="m")
    program.write_code = write_code
    program.instruction_hash = lambda: "h"
    pred = program(scenario_id="x", question="How many failed?")
    assert len(errors) == 2 and "counted_ids" in errors[1]
    assert pred.answer == "1" and pred.counted_ids == ["WO0"]
    assert not pred.aggregation_error


def test_forward_reports_persistently_missing_counted_ids(monkeypatch):
    _patch_data(monkeypatch, _records(), _tags())
    errors = []

    def write_code(previous_error, **_):
        errors.append(previous_error)
        return types.SimpleNamespace(aggregation_code="def aggregate(rows): return {'answer': 1}")

    program = lo.LabelOnceProgram(tag_model="m")
    program.write_code = write_code
    program.instruction_hash = lambda: "h"
    pred = program(scenario_id="x", question="How many failed?")
    assert len(errors) == 2
    assert "counted_ids" in pred.aggregation_error
    assert pred.answer == "" and pred.counted_ids == []


def test_salvage_code_recovers_messy_small_model_replies():
    from harness.aggregate import salvage_code

    good = "def aggregate(rows):\n    return {'answer': len(rows), 'counted_ids': []}"
    # code, then a fence and a second (final) version
    two_versions = ("def aggregate(rows):\n    return {'answer': 1, 'counted_ids': []}\n```\nNow refined:\n"
                    "```python\n" + good + "\n```\nDone.")
    assert "len(rows)" in salvage_code(two_versions)
    # prose after the code
    assert salvage_code(good + "\n\nRefined approach:\n- simpler parsing") .strip().endswith("'counted_ids': []}")
    # JSON object with escaped newlines
    as_json = '{"aggregation_code": "' + good.replace("\n", "\n") + '"}'
    assert salvage_code(as_json).strip() == good
    # one function under another name gets an alias; a function without return is not used
    assert salvage_code("def solve(rows):\n    return {'answer': 0}").rstrip().endswith("aggregate = solve")
    assert salvage_code("def aggregate(rows):\n    x = 1") is None
    assert salvage_code("# ]]\n    ...") is None


def test_run_code_lenient_accepts_bare_answers():
    import pytest
    from harness.aggregate import AggregationError, run_code

    rows = [{"id": "WO1"}, {"id": "WO2"}]
    bare = "def aggregate(rows):\n    return {'replace': 2, 'repair': 0}\n"
    with pytest.raises(AggregationError):
        run_code(bare, rows)
    assert run_code(bare, rows, lenient=True) == {"answer": {"replace": 2, "repair": 0}, "counted_ids": [],
                                                 "counted_ids_complete": False}
    odd_ids = "def aggregate(rows):\n    return {'answer': 1, 'counted_ids': ['WO1', 'nope', 3]}\n"
    assert run_code(odd_ids, rows, lenient=True)["counted_ids"] == ["WO1"]


def test_counted_nothing():
    assert lo.counted_nothing({"answer": 0, "counted_ids": []})
    assert lo.counted_nothing({"answer": {"replace": 0, "repair": 0}, "counted_ids": []})
    assert lo.counted_nothing({"answer": [], "counted_ids": []})
    assert not lo.counted_nothing({"answer": {"replace": 2, "repair": 0}, "counted_ids": []})
    assert not lo.counted_nothing({"answer": 0, "counted_ids": ["WO1"]})


def test_robust_zero_retry_requires_a_wrong_object_prefix(monkeypatch):
    _patch_data(monkeypatch, _records(), _tags())
    cls = "DrivingObject / CombustionEngine"
    correct = ("def aggregate(rows):\n"
               f"    ids = [r['id'] for r in rows if any(e['class'] == {cls!r} for e in r['objects'])]\n"
               "    return {'answer': len(ids), 'counted_ids': ids}")
    wrong = correct.replace(cls, "PhysicalObject / " + cls)
    for first, second, expected_answer, expected_retry in (
        (correct.replace(cls, "Pump"), None, "0", False),
        (correct.replace("if any", "if r['id'] == 'absent' and any"), None, "0", False),
        (wrong, correct, "1", True),
        (wrong, wrong, "0", True),
        (wrong.replace("len(ids)", "{'failed': len(ids)}"),
         correct.replace("len(ids)", "{'failed': bool(ids)}"), '{"failed": 0}', True),
        (wrong, "def aggregate(rows): return {'answer': 77, 'counted_ids': []}", "0", True),
        (wrong.replace("if any", "if r['id'] == 'absent' and any"), None, "0", False),
    ):
        errors = []
        codes = iter([first] if second is None else [first, second])

        def writer(previous_error, **_):
            errors.append(previous_error)
            return types.SimpleNamespace(aggregation_code=next(codes))

        program = lo.LabelOnceProgram(tag_model="m", robust_code=True)
        program.write_code = writer
        program.instruction_hash = lambda: "h"
        pred = program(scenario_id="x", question="How many?")
        assert pred.answer == expected_answer
        assert len(errors) == 1 + expected_retry
        if expected_retry:
            assert repr(cls) in errors[1] and repr("PhysicalObject / " + cls) in errors[1]
            assert pred.reasks == (["nothing counted"] if second == correct else ["nothing counted (kept first code)"])
        else:
            assert pred.reasks == []


def test_salvage_wraps_a_printing_script_and_lenient_rejects_none():
    import pytest
    from harness.aggregate import AggregationError, run_code, salvage_code

    script = ("import json\ntotal = 0\nfor r in rows:\n    total += 1\n"
              "print(json.dumps({'adjust': 0, 'replace': total}))\n")
    fixed = salvage_code(script)
    assert fixed and "def aggregate(rows)" in fixed
    rows = [{"id": "WO1"}, {"id": "WO2"}]
    assert run_code(fixed, rows, lenient=True)["answer"] == {"adjust": 0, "replace": 2}
    with pytest.raises(AggregationError):
        run_code("def aggregate(rows):\n    return None\n", rows, lenient=True)


def test_saved_trace_distinguishes_missing_ids_from_explicit_zero(monkeypatch):
    import json
    from harness.run import prediction_json

    _patch_data(monkeypatch, _records(), _tags())
    for expression, complete, answer in [
        ("3", False, "3"),
        ("0", False, "0"),
        ("{'answer': 0, 'counted_ids': []}", True, "0"),
        ("{'answer': 2, 'counted_ids': ['WO0', 'absent']}", False, "2"),
    ]:
        program = lo.LabelOnceProgram(tag_model="m", robust_code=True)
        program.write_code = lambda **_: types.SimpleNamespace(aggregation_code=f"def aggregate(rows): return {expression}")
        program.instruction_hash = lambda: "h"
        saved = json.loads(prediction_json(program(scenario_id="x", question="How many?")))
        assert saved["answer"] == answer and not saved["aggregation_error"]
        assert saved["counted_ids_complete"] is complete
        assert saved["counted_profile"].get("n") == (0 if complete else None)
        if not complete:
            assert "nothing counted" not in saved["reasks"]


def test_count_based_review_skips_missing_evidence(monkeypatch):
    _patch_data(monkeypatch, _records(), _tags())
    program = lo.LabelOnceProgram(tag_model="m", robust_code=True, review_rounds=1)
    program.write_code = lambda **_: types.SimpleNamespace(aggregation_code="def aggregate(rows): return 3")
    program.instruction_hash = lambda: "h"

    def unexpected_check(**kwargs):
        raise AssertionError("review received unknown count")

    program.check = unexpected_check
    pred = program(scenario_id="x", question="How many?")
    assert pred.answer == "3" and not pred.counted_ids_complete and pred.review == []


def test_zero_rewrite_once_and_fallback(monkeypatch):
    from common.lm import MeteredLM

    _patch_data(monkeypatch, _records(), _tags())
    zero = "def aggregate(rows): return {'answer': 0, 'counted_ids': []}"
    one = "def aggregate(rows): return {'answer': 1, 'counted_ids': [rows[0]['id']]}"
    unknown = "def aggregate(rows): return 0"
    lm = MeteredLM("openai/dummy", num_retries=7)
    for original, reply, final, events in [
        (zero, one, one, ["zero rewrite"]),
        (zero.replace("0,", "[],"), one, one, ["zero rewrite"]),
        (zero, zero, zero, ["zero rewrite"]),
        (zero, ValueError("parse failed"), zero, ["zero rewrite (kept original)"]),
        (zero, "def aggregate(rows): return 1 / 0", zero, ["zero rewrite (kept original)"]),
        (one, None, one, []),
        (unknown, None, unknown, []),
    ]:
        calls = []
        def writer(previous_error, **kwargs):
            calls.append(previous_error)
            if len(calls) == 1:
                return types.SimpleNamespace(aggregation_code=original)
            assert len(calls) == 2 and original in previous_error and "Previous answer:" in previous_error
            assert lm.num_retries == 0 and not lo.dspy.settings.adapter.use_json_adapter_fallback
            if isinstance(reply, Exception):
                raise reply
            return types.SimpleNamespace(aggregation_code=reply)

        program = lo.LabelOnceProgram(tag_model="dummy", robust_code=True, rewrite_zero_once=True)
        program.write_code = writer
        program.instruction_hash = lambda: "synthetic"
        pred = program(scenario_id="x", question="How many?")
        assert pred.code == final and pred.reasks == events and not pred.aggregation_error
        assert pred.answer == ("1" if final == one else "0")
        assert pred.counted_ids == (["WO0"] if final == one else [])
        assert len(calls) == 1 + bool(events) and lm.num_retries == 7


def test_malformed_zero_rewrite_does_not_issue_adapter_fallback(monkeypatch):
    from dspy.utils.dummies import DummyLM

    _patch_data(monkeypatch, _records(), _tags())
    zero = "def aggregate(rows): return {'answer': 0, 'counted_ids': []}"
    lm = DummyLM([{"reasoning": "initial", "aggregation_code": zero}, {"reasoning": "missing code field"}])
    program = lo.LabelOnceProgram(tag_model="dummy", robust_code=True, rewrite_zero_once=True)
    with lo.dspy.context(lm=lm, adapter=lo.StaticFirstAdapter()):
        result = program(scenario_id="x", question="How many?")
    assert len(lm.history) == 2
    assert (result.code, result.answer, result.reasks) == (zero, "0", ["zero rewrite (kept original)"])


def test_mixed_count_answer_skips_zero_rewrite(monkeypatch):
    _patch_data(monkeypatch, _records(), _tags())
    code = "def aggregate(rows): return {'answer': {'repair': '3', 'replace': 0}, 'counted_ids': []}"
    calls = []
    def writer(**kwargs):
        calls.append(kwargs)
        return types.SimpleNamespace(aggregation_code=code)
    program = lo.LabelOnceProgram("dummy", robust_code=True, rewrite_zero_once=True)
    program.write_code = writer
    program.instruction_hash = lambda: "synthetic"
    pred = program(scenario_id="x", question="Report counts.")
    assert len(calls) == 1 and pred.code == code and pred.reasks == []
    for unknown in ("unknown", None, False, {}, "1e-9999"):
        assert not lo.counted_nothing({"answer": {"a": [0, unknown]}, "counted_ids": []})
    assert lo.counted_nothing({"answer": {"a": ["0.00", 0]}, "counted_ids": []})
    assert not lo.counted_nothing({"answer": "[" * 2000 + "0" + "]" * 2000, "counted_ids": []})


def test_result_marker_inside_answer():
    from harness.aggregate import run_code

    code = """def aggregate(rows):
        print('@@RESULT@@debug')
        return {'answer': {'label': 'first\\n@@RESULT@@last'}, 'counted_ids': []}"""
    assert run_code(code, [])["answer"] == {"label": "first\n@@RESULT@@last"}


def test_invalid_rewrite_frame_keeps_original(monkeypatch):
    from harness import aggregate

    _patch_data(monkeypatch, _records(), _tags())
    original = "def aggregate(rows): return {'answer': 0, 'counted_ids': []}"
    revised = original.replace("0,", "1,")
    codes = iter([original, revised])
    run = aggregate.subprocess.run
    def corrupt_rewrite(*args, **kwargs):
        proc = run(*args, **kwargs)
        if revised in kwargs["input"]:
            proc.stdout = "\n@@RESULT@@{"
        return proc
    monkeypatch.setattr(aggregate.subprocess, "run", corrupt_rewrite)
    program = lo.LabelOnceProgram("dummy", robust_code=True, rewrite_zero_once=True)
    program.write_code = lambda **_: types.SimpleNamespace(aggregation_code=next(codes))
    program.instruction_hash = lambda: "synthetic"
    pred = program(scenario_id="x", question="How many?")
    assert (pred.code, pred.answer, pred.counted_ids, pred.counted_ids_complete) == (original, "0", [], True)
    assert pred.reasks == ["zero rewrite (kept original)"] and not pred.aggregation_error


def test_literal_mismatches_names_near_misses():
    tags = _tags()
    seized, engine = {"i": 1, "kind": "states", "text": "seized", "class": "FailedState"}, \
        {"i": 0, "kind": "objects", "text": "engine", "class": "DrivingObject / CombustionEngine"}
    tags["WO0"]["relations"] = [{"type": "hasPatient", "head": seized, "tail": engine}]
    rows = lo.build_rows(_records(), tags)
    code = ("def aggregate(rows):\n"
            "    n = [r['id'] for r in rows if any(s['class'] == 'failedstate' for s in r['states'])\n"
            "         and any(o['class'] == 'drivingobject/combustionengine' for o in r['objects'])\n"
            "         and any(str(x).find('-haspatient->') >= 0 for x in r['relations'])]\n"
            "    return {'answer': len(n), 'counted_ids': n}\n")
    found = lo.literal_mismatches(code, rows)
    assert any("'failedstate'" in f and "'FailedState'" in f for f in found)
    assert any("'drivingobject/combustionengine'" in f and "'DrivingObject / CombustionEngine'" in f for f in found)
    assert any("'-haspatient->'" in f and "'hasPatient'" in f for f in found)
    assert lo.literal_mismatches("def aggregate(rows):\n    return {'answer': 0, 'counted_ids': []}\n", rows) == []
    good = "def aggregate(rows):\n    x = 'FailedState'\n    return {'answer': 0, 'counted_ids': []}\n"
    assert lo.literal_mismatches(good, rows) == []


def test_rewrite_literals_fixes_compared_strings_only():
    rows = lo.build_rows(_records(), _tags())
    code = ("def aggregate(rows):\n"
            "    counts = {'failedstate': 0}\n"
            "    for r in rows:\n"
            "        if any(s['class'] == 'failedstate' for s in r['states']):\n"
            "            counts['failedstate'] += 1\n"
            "    return {'answer': counts, 'counted_ids': []}\n")
    fixed = lo.rewrite_literals(code, rows)
    assert "== 'FailedState'" in fixed and "counts['failedstate']" in fixed and "{'failedstate': 0}" in fixed
    assert lo.run_code(fixed, rows)["answer"] == {"failedstate": 1}
    assert lo.rewrite_literals("def aggregate(rows):\n    return {'answer': 0, 'counted_ids': []}\n", rows) is None


def test_helpers_resolve_classes_and_raise_did_you_mean():
    from harness.aggregate import AggregationError, run_code
    tags = _tags()
    seized, engine = {"i": 1, "kind": "states", "text": "seized", "class": "FailedState"}, \
        {"i": 0, "kind": "objects", "text": "engine", "class": "DrivingObject / CombustionEngine"}
    tags["WO0"]["relations"] = [{"type": "hasPatient", "head": seized, "tail": engine}]
    rows = lo.build_rows(_records(), tags)
    code = ("def aggregate(rows):\n"
            "    a = [r['id'] for r in rows if has_entity(r, 'state', 'undesirablestate')]\n"
            "    b = [r['id'] for r in rows if find_relations(r, 'hasparticipant/haspatient', head_class='failed state',\n"
            "                                                 tail_kind='objects', tail_class='drivingobject')]\n"
            "    c = [r['id'] for r in rows if 'DrivingObject / CombustionEngine' in entity_classes(r, 'objects')]\n"
            "    return {'answer': [len(a), len(b), len(c)], 'counted_ids': a}\n")
    assert run_code(code, rows, helpers=True)["answer"] == [2, 1, 1]
    bad = "def aggregate(rows):\n    return {'answer': sum(has_entity(r, 'states', 'Broken') for r in rows), 'counted_ids': []}\n"
    try:
        run_code(bad, rows, helpers=True)
        raise AssertionError("expected an error")
    except AggregationError as exc:
        assert "no states class 'Broken'" in str(exc)
    assert lo.uses_tags("def aggregate(rows):\n    return {'answer': sum(has_entity(r, 'x') for r in rows)}\n")
    assert "find_relations(" in lo.HELPERS_DOC


def test_counted_ids_provenance_without_changing_answers():
    """Mark unknown provenance in lenient mode and require explicit evidence in strict mode."""
    import pytest

    from harness.aggregate import AggregationError, run_code
    rows = [{"id": "WO0"}, {"id": "WO1"}]
    bare = run_code("def aggregate(rows):\n    return 2\n", rows, lenient=True)
    assert bare == {"answer": 2, "counted_ids": [], "counted_ids_complete": False}
    with pytest.raises(AggregationError, match="counted_ids"):
        run_code("def aggregate(rows):\n    return {'answer': 1}\n", rows)
    full = run_code("def aggregate(rows):\n    return {'answer': 1, 'counted_ids': ['WO0']}\n", rows)
    assert "counted_ids_complete" not in full
    explicit_zero = run_code("def aggregate(rows):\n    return {'answer': 0, 'counted_ids': []}\n", rows)
    assert "counted_ids_complete" not in explicit_zero
    assert lo.counted_nothing(explicit_zero)
    assert not lo.counted_nothing({"answer": 0, "counted_ids": [], "counted_ids_complete": False})
    assert "Rows counted: unknown" in lo.answer_summary(bare, [])


def test_rewrite_literals_strips_an_extra_physicalobject_prefix():
    rows = lo.build_rows(_records(), _tags())
    code = ("def aggregate(rows):\n"
            "    ids = [r['id'] for r in rows if any(o['class'] == 'PhysicalObject / DrivingObject / CombustionEngine'\n"
            "                                        for o in r['objects'])]\n"
            "    return {'answer': len(ids), 'counted_ids': ids}\n")
    fixed = lo.rewrite_literals(code, rows)
    assert "'DrivingObject / CombustionEngine'" in fixed and lo.run_code(fixed, rows)["answer"] == 1
    assert any("'DrivingObject / CombustionEngine'" in f for f in lo.literal_mismatches(code, rows))
