"""Offline checks for evidence-triggered exploration and the paired CLI."""

import sys

import dspy
import pytest
from dspy.utils.dummies import DummyLM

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


@pytest.mark.parametrize(("policy", "checks", "first_code", "calls", "reason"), [
    ("fixed-two", FILTERS, "print(len(rows))", 2, "fixed_two"),
    ("fixed-one", [], "print(len(rows))", 1, "fixed_one"),
    ("evidence", FILTERS, "print(len(rows))", 1, "supported"),
    ("evidence", [], "print(len(rows))", 2, "invalid"),
    ("evidence", FILTERS, "print(len(rows)); raise ValueError('fixture')", 2, "first_probe_failed"),
])
def test_exploration_executes_at_most_two_rounds(policy, checks, first_code, calls, reason):
    lm = DummyLM([{"exploration_code": first_code, "evidence_checks": checks},
                  {"exploration_code": "print(len(rows))"}])
    program = label_once.LabelOnceProgram("dummy", exploration_policy=policy)
    with dspy.context(lm=lm, adapter=label_once.StaticFirstAdapter()):
        findings, trace = program._explore_with_evidence("Count completed work orders.", "", "", ROWS)
    assert len(lm.history) == calls
    assert trace["rounds_requested"] == calls and trace["decision"] == reason
    assert "Local evidence assessment" in findings


def test_paired_cli_checks_required_inputs_before_loading_data(monkeypatch):
    args = ["runner", "--split", "val", "--program", "label_once", "--name", "fixture",
            "--task-model", "dummy", "--compare-exploration", "--threads", "1"]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        run._args()
    monkeypatch.setattr(sys, "argv", args + ["--tags-file", "fixture.json"])
    assert run._args().compare_exploration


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


def test_paired_runner_through_cli_with_synthetic_data(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    from harness.tagging import KINDS

    with pytest.raises(SystemExit):
        monkeypatch.setattr(sys, "argv", ["runner", "--split", "test", "--program", "label_once",
                                         "--task-model", "dummy", "--tags-file", "fixture",
                                         "--name", "forbidden", "--compare-exploration", "--threads", "1"])
        run._args()

    tags_path = tmp_path / "source-tags.json"
    tags = {"fixture-id": {kind: [] for kind in KINDS}}
    tags_path.write_text(json.dumps({"tags": tags}), encoding="utf-8")
    records = [{"wonum": "fixture-id", "description": "Completed inspection.", "status": "COMP"}]
    monkeypatch.setattr(label_once, "load_records", lambda _: records)
    monkeypatch.setattr(label_once, "load_reference", lambda: "")
    monkeypatch.setattr(label_once, "load_guidelines", lambda: "")
    monkeypatch.setattr(run, "load_records", lambda _: records)
    monkeypatch.setattr(run, "out_dir", lambda: tmp_path)

    def load_split(name):
        assert name == "val"
        return ["5"]

    def load_scenario(sid, *, with_answer=False):
        assert sid == "5"
        return SimpleNamespace(question="Count completed work orders.", ground_truth="1" if with_answer else None)

    monkeypatch.setattr(run, "load_split", load_split)
    monkeypatch.setattr(run, "load_scenario", load_scenario)
    models = []
    code = "def aggregate(rows):\n    return {'answer': len(rows), 'counted_ids': [r['id'] for r in rows]}"

    class MeteredDummy(DummyLM):
        calls = input_tokens = output_tokens = cache_read_tokens = cache_write_tokens = priced_responses = 0
        reported_cost_usd = 0.0

        def update_history(self, entry):
            self.calls += 1
            self.input_tokens += 20
            self.output_tokens += 8
            self.priced_responses += 1
            self.reported_cost_usd += 0.001
            super().update_history(entry)

    def make_lm(*args, **kwargs):
        lm = MeteredDummy({"[[ ## previous_error ## ]]": {"reasoning": "Count rows.", "aggregation_code": code},
                           "Follow-up:": {"exploration_code": "print(len(rows))"},
                           "nothing yet": {"exploration_code": "print(len(rows))", "evidence_checks": FILTERS}})
        models.append(lm)
        return lm

    def score(pairs):
        assert pairs == [("1", "1")] * 6
        return [{"strict_exact_match_accuracy": 1.0,
                 "details": [{"exact": True, "gold_value": gold, "model_value": answer}]}
                for gold, answer in pairs]

    monkeypatch.setattr(run, "make_lm", make_lm)
    monkeypatch.setattr(run, "official_scores", score)
    monkeypatch.setattr(sys, "argv", ["runner", "--split", "val", "--program", "label_once", "--name", "fixture",
                                     "--task-model", "dummy", "--compare-exploration", "--threads", "1",
                                     "--tags-file", str(tags_path), "--repeats", "2"])
    run.main()
    folder = tmp_path / "fixture"
    assert (folder / "tags.snapshot.json").read_bytes() == tags_path.read_bytes()
    first_prompts = [lm.history[0]["messages"] for lm in models]
    assert len(first_prompts) == 6 and all(prompt == first_prompts[0] for prompt in first_prompts)
    summary = json.loads((folder / "exploration-comparison.json").read_text())
    rows = [json.loads(line) for line in (folder / "summary.jsonl").read_text().splitlines()]
    assert len(rows) == 6 and {(r["arm"], r["rep"]) for r in rows} == {
        (policy, rep) for policy in ("fixed-one", "fixed-two", "evidence") for rep in (0, 1)
    }
    assert all(r["exploration"]["writer_attempts"] == ["executed"] for r in rows)
    assert all(r["strict"] for r in rows)
    assert {arm: result["calls"] for arm, result in summary.items()} == {
        "fixed-two": 6, "fixed-one": 4, "evidence": 4
    }
    assert summary["fixed-two"]["reported_cost_usd"] == pytest.approx(0.006)
    assert len(list(folder.glob("*_r*_*.json"))) == 6
