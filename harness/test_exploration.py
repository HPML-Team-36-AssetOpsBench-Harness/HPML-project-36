"""Offline checks for evidence-triggered exploration."""

import dspy
import pytest
from dspy.utils.dummies import DummyLM

from common.adapter import StaticFirstAdapter
from harness import label_once, run
from harness.evidence import assess_checks


ROWS = [
    {"id": "example-1", "status": "COMP", "location": "North", "states": [{"class": "FailedState"}],
     "relations": [{"type": "hasPatient", "head": {"class": "FailedState"}, "tail": {"class": "Pump"}}]},
    {"id": "example-2", "status": "APPR", "location": "South", "states": [{"class": "DegradedState"}],
     "relations": []},
]
FILTERS = [{"kind": "raw", "field": "status", "value": "COMP"}]


def test_verifies_fields_tags_and_linked_relations_from_rows():
    checks = FILTERS + [
        {"kind": "tag", "field": "states", "value": "FailedState"},
        {"kind": "relation", "type": "hasPatient", "head": "FailedState", "tail": "Pump"},
        {"kind": "group", "field": "location"},
    ]
    result = assess_checks("Count failed states linked to pumps for each location.", checks, ROWS)
    assert result["status"] == "supported"
    assert [probe["rows"] for probe in result["checks"]] == [1, 1, 1, 2]


@pytest.mark.parametrize(("question", "checks", "status"), [
    ("Count completed work orders for each location.", FILTERS, "missing_kind"),
    ("Count completed work orders linked to pumps.", FILTERS, "missing_kind"),
    ("Count completed and degraded work orders.", FILTERS + [
        {"kind": "tag", "field": "states", "value": "DegradedState"}], "no_joint_rows"),
    ("Count work orders.", [{"kind": "raw", "field": "status", "value": "BAD"}], "unsupported"),
    ("Count work orders.", [{"kind": "raw", "field": "status", "value": "COMP", "rows": 100}], "invalid"),
    ("Count work orders.", [], "invalid"),
])
def test_uncertain_evidence_is_reported(question, checks, status):
    assert assess_checks(question, checks, ROWS)["status"] == status


@pytest.mark.parametrize(("checks", "first_code", "calls"), [
    (FILTERS, "print(len(rows))", 1),
    ([], "print(len(rows))", 2),
    (FILTERS, "", 2),
    (FILTERS, "print(len(rows)); raise ValueError('fixture')", 2),
])
def test_adaptive_exploration_requests_followup_only_for_evidence_gaps(checks, first_code, calls):
    lm = DummyLM([{"exploration_code": first_code, "evidence_checks": checks},
                  {"exploration_code": "print(len(rows))"}])
    program = label_once.LabelOnceProgram("dummy", explore_rounds=2, adaptive_explore=True)
    with dspy.context(lm=lm, adapter=StaticFirstAdapter()):
        findings = program._explore("Count completed work orders.", "", "", ROWS)
    assert len(lm.history) == calls
    assert program.round2_skipped is (calls == 1)
    assert "Local evidence assessment" in findings
    assert ("### Follow-up" in findings) == (calls == 2)


def test_default_exploration_uses_two_legacy_probes():
    lm = DummyLM([{"exploration_code": "print(len(rows))"},
                  {"exploration_code": "print(1)"}])
    program = label_once.LabelOnceProgram("dummy", explore_rounds=2)
    with dspy.context(lm=lm, adapter=StaticFirstAdapter()):
        findings = program._explore("Count completed work orders.", "", "", ROWS)
    assert len(lm.history) == 2
    assert findings == "### Snippet 1\nprint(len(rows))\n### Output 1\n2\n\n\n### Snippet 2\nprint(1)\n### Output 2\n1\n\n\n"


def test_cli_requires_explicit_a1_opt_in():
    args = ["--split", "train", "--program", "label_once", "--name", "fixture",
            "--task-model", "dummy", "--explore-rounds", "2"]
    assert not run.make_program(run._args(args)).adaptive_explore
    assert run.make_program(run._args([*args, "--adaptive-explore"])).adaptive_explore


def test_local_checks_respect_named_groups_and_state_cues():
    wrong_group = FILTERS + [{"kind": "group", "field": "status"}]
    assert assess_checks("Count work orders for each location.", wrong_group, ROWS)["missing_group_fields"] == ["location"]
    assert assess_checks("Count failed work orders.", FILTERS, ROWS)["missing_kinds"] == ["state"]


def test_strict_probe_ignores_stderr_only_output(monkeypatch):
    import subprocess

    from harness import aggregate

    def stderr_only(*args, **kwargs):
        return subprocess.CompletedProcess([], 0, "", "not an observation")

    monkeypatch.setattr(aggregate.subprocess, "run", stderr_only)
    assert aggregate.run_explore("print(1)", ROWS, require_success=True) == "(no output)"
