"""Offline tests for the term dictionary (no model calls)."""

from __future__ import annotations

from types import SimpleNamespace

from common.cost import cost
from harness.dictionary import (_classify_batch, apply_dictionary, collect_terms, decide, inconsistency, norm,
                                parse_votes)

CLASSES = {"DrivingObject / CombustionEngine", "GeneratingObject / PumpingObject", "ProtectingObject / WearProtectingObject"}

RECORDS = [{"wonum": "A1", "description": "Pump leaking"}, {"wonum": "A2", "description": "replace pump seal"},
           {"wonum": "A3", "description": "engine failed"}]


def _tags():
    return {
        "A1": {"objects": [{"text": "Pump", "class": "GeneratingObject / PumpingObject", "i": 0}],
               "activities": [], "states": [], "processes": [{"text": "leaking", "class": "UndesirableProcess", "i": 1}],
               "properties": [],
               "relations": [{"type": "hasPatient", "head": {"i": 1, "kind": "processes", "text": "leaking",
                                                             "class": "UndesirableProcess"},
                              "tail": {"i": 0, "kind": "objects", "text": "Pump",
                                       "class": "GeneratingObject / PumpingObject"}}]},
        "A2": {"objects": [{"text": "pump", "class": "DrivingObject / CombustionEngine", "i": 1}],
               "activities": [{"text": "replace", "class": "Replace", "i": 0}], "states": [], "processes": [],
               "properties": [], "relations": []},
        "A3": {"objects": [{"text": "engine", "class": "DrivingObject / CombustionEngine", "i": 0}],
               "activities": [], "states": [{"text": "failed", "class": "FailedState", "i": 1}], "processes": [],
               "properties": [], "relations": []},
    }


def test_norm():
    assert norm("  Pump. ") == "pump" and norm("Oil  Filter") == "oil filter"


def test_collect_terms_merges_case_and_counts_classes():
    terms = {(e["kind"], e["term"]): e for e in collect_terms(RECORDS, _tags())}
    pump = terms[("objects", "pump")]
    assert pump["classes"] == {"GeneratingObject / PumpingObject": 1, "DrivingObject / CombustionEngine": 1}
    assert len(pump["examples"]) == 2 and ("states", "failed") in terms
    assert sorted(e["id"] for e in terms.values()) == list(range(len(terms)))


def test_parse_votes_keeps_only_valid_classes_of_the_same_kind():
    batch = [{"id": 0, "kind": "objects"}, {"id": 1, "kind": "states"}, {"id": 2, "kind": "objects"}]
    items = [{"id": 0, "class": "PhysicalObject / GeneratingObject / PumpingObject"},
             {"id": 1, "class": "PhysicalObject / DrivingObject / CombustionEngine"},  # wrong kind
             {"id": 2, "class": "PhysicalObject / NotAClass"},  # unknown class
             {"id": "x", "class": "FailedState"}, {"id": 9, "class": "FailedState"}]  # bad and unknown ids
    assert parse_votes(items, batch, CLASSES) == {0: "GeneratingObject / PumpingObject"}


def test_decide_needs_a_strict_majority_of_planned_votes():
    assert decide(["a", "a", "b"], 3) == "a"
    assert decide(["a", "b", "c"], 3) is None
    assert decide(["a"], 3) is None  # two votes failed: not enough evidence
    assert decide([], 3) is None


def test_apply_dictionary_sets_class_everywhere_and_updates_relations():
    dictionary = {"entries": {
        "objects|pump": {"class": "GeneratingObject / PumpingObject"},
        "processes|leaking": {"class": None},  # no majority: left as tagged
    }}
    tags = _tags()
    new, changed = apply_dictionary(tags, dictionary)
    assert changed == 1
    assert new["A2"]["objects"][0]["class"] == "GeneratingObject / PumpingObject"
    assert new["A1"]["processes"][0]["class"] == "UndesirableProcess"
    assert new["A1"]["relations"][0]["tail"]["class"] == "GeneratingObject / PumpingObject"
    assert tags["A2"]["objects"][0]["class"] == "DrivingObject / CombustionEngine"  # original untouched
    assert inconsistency(tags)["terms_with_several_classes"] == 1
    assert inconsistency(new)["terms_with_several_classes"] == 0


def test_classify_batch_retries_once_and_parses():
    calls = []

    def predict(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise ValueError("unparseable")
        return SimpleNamespace(term_classes=[{"id": 0, "class": "PhysicalObject / DrivingObject / CombustionEngine"}])

    votes = _classify_batch(predict, None, "REF", "GUIDE", [{"id": 0, "kind": "objects", "term": "engine",
                                                             "classes": {"DrivingObject / CombustionEngine": 1},
                                                             "examples": ["engine failed"]}], CLASSES)
    assert votes == {0: "DrivingObject / CombustionEngine"} and len(calls) == 2
    assert "engine" in calls[0]["terms"] and calls[0]["reference"] == "REF"
    assert "CombustionEngine" not in calls[0]["terms"]  # blind to how the notes were tagged


def test_cost():
    assert cost("anthropic/claude-sonnet-5", 1_000_000, 100_000) == 2.0 + 1.0
    assert abs(cost("anthropic/claude-sonnet-5", 1_000_000, 0, cache_read=1_000_000) - 0.2) < 1e-9
    assert cost("anthropic/unknown-model", 1, 1) is None


def test_parse_format_and_apply_edits():
    from harness.dictionary import apply_edits, format_edits, known_terms, parse_edits

    tags = _tags()
    text = ("objects | Pump -> PhysicalObject / DrivingObject / CombustionEngine  # reason\n"
            "objects | valve -> PhysicalObject / DrivingObject / CombustionEngine\n"  # term not in the notes
            "states | failed -> PhysicalObject / DrivingObject / CombustionEngine\n"  # wrong kind
            "not an edit")
    edits = parse_edits(text, known_terms(tags), CLASSES)
    assert edits == {"objects|pump": "DrivingObject / CombustionEngine"}
    assert format_edits(edits) == "objects | pump -> PhysicalObject / DrivingObject / CombustionEngine"
    new, changed = apply_edits(tags, edits)
    assert changed == 1 and new["A1"]["objects"][0]["class"] == "DrivingObject / CombustionEngine"


def test_scheme_examples_use_only_terms_listed_under_one_class():
    from harness.dictionary import scheme_edits, scheme_examples

    reference = "\n".join([
        "| Type | Description | Example Terms |",
        "|---|---|---|",
        "| PhysicalObject / ProtectingObject / WearProtectingObject | | grease, liner, oil |",
        "| PhysicalObject / GeneratingObject / PumpingObject | | pump, oil |",  # oil twice: ambiguous
        "| PhysicalObject / DrivingObject / CombustionEngine | | engine |",
        "| State / UndesirableState / FailedState | | failed, broken |",
        "| Activity / SupportingActivity | |---|"])
    classes = CLASSES | {"ProtectingObject / WearProtectingObject"}
    ex = scheme_examples(reference, classes)
    assert ex[("objects", "grease")] == "ProtectingObject / WearProtectingObject"
    assert ex[("objects", "pump")] == "GeneratingObject / PumpingObject"
    assert ("objects", "oil") not in ex
    assert ex[("states", "failed")] == "FailedState"
    edits = scheme_edits(_tags(), reference, classes)
    assert edits == {"objects|pump": "GeneratingObject / PumpingObject", "objects|engine": "DrivingObject / CombustionEngine",
                     "states|failed": "FailedState"}
