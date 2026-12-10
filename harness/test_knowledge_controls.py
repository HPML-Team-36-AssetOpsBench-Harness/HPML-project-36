"""Offline tests for the same-knowledge controls (no network, no private data)."""

import json

import dspy
import pytest

from harness import direct, knowledge_pack as kp
from harness.label_once import build_rows

TAGS = {
    "WO1": {"objects": [{"text": "pump", "class": "GeneratingObject / LiquidFlowGeneratingObject", "i": 1}],
            "activities": [], "states": [{"text": "broken", "class": "FailedState", "i": 0}],
            "processes": [], "properties": [],
            "relations": [{"type": "hasPatient",
                           "head": {"i": 0, "kind": "states", "text": "broken", "class": "FailedState"},
                           "tail": {"i": 1, "kind": "objects", "text": "pump",
                                    "class": "GeneratingObject / LiquidFlowGeneratingObject"}}]},
}
RECORDS = [
    {"wonum": "WO1", "description": "broken pump", "assetnum": "A1", "location": "L1", "status": "COMP",
     "worktype": "CM", "wopriority": 2},
    {"wonum": "WO2", "description": "check valve", "assetnum": None, "location": "L2", "status": "COMP",
     "worktype": "PM", "wopriority": 3},
]


@pytest.fixture
def tags_file(tmp_path):
    path = tmp_path / "tags.json"
    path.write_text(json.dumps({"tags": TAGS}), encoding="utf-8")
    return str(path)


def test_knowledge_levels():
    assert kp.knowledge_sections("none") == {}
    ref = kp.knowledge_sections("reference")
    assert set(ref) == {"reference", "guidelines"} and "FailedState" in ref["reference"]
    full = kp.knowledge_sections("tags", TAGS)
    assert full["reference"] == ref["reference"] and full["guidelines"] == ref["guidelines"]
    assert "answer key was computed from tags" in full["tag_guidance"]
    assert "FailedState (1)" in full["tag_guidance"]
    with pytest.raises(ValueError):
        kp.knowledge_sections("tags")


def test_stirrup_pack(tmp_path, tags_file):
    out = kp.write_pack(tmp_path / "pack", "tags", tags_file)
    prompt = (out / "prompt.md").read_text(encoding="utf-8")
    assert "knowledge/maintie_tags.json" in prompt and "## MaintIE annotation guidelines" in prompt
    assert json.loads((out / "workspace" / kp.TAGS_WORKSPACE_FILE).read_text()) == TAGS
    ref_only = kp.write_pack(tmp_path / "ref", "reference")
    assert not (ref_only / "workspace").exists()
    assert "maintie_tags.json" not in (ref_only / "prompt.md").read_text(encoding="utf-8")


def test_pack_refuses_repo_folder(tags_file):
    with pytest.raises(SystemExit):
        kp.main(["--level", "tags", "--tags-file", tags_file, "--out", str(kp.Path(kp.__file__).parent / "x")])


def test_row_lines():
    rows = build_rows(RECORDS, TAGS)
    tagged = direct.row_line(rows[0], with_tags=True)
    assert tagged.startswith("WO1 | assetnum=A1 | location=L1")
    assert "'broken pump'" in tagged and "state: broken=FailedState" in tagged
    assert "rel: broken -hasPatient-> pump" in tagged
    assert direct.row_line(rows[1], with_tags=True).endswith("tags: (tagging failed)")
    assert "state:" not in direct.row_line(rows[0], with_tags=False)
    text = direct.work_orders_text(rows, with_tags=False)
    assert text.startswith("2 work orders.") and "WO2" in text


def test_clean_answer():
    assert direct.clean_answer("```json\n{\"a\": 1}\n```") == '{"a": 1}'
    assert direct.clean_answer(" 42 ") == "42"


class _Fake(dspy.Module):
    def __init__(self):
        super().__init__()
        self.seen = None

    def __call__(self, **kw):
        self.seen = kw
        return dspy.Prediction(reasoning="r", answer="```\n1\n```")


@pytest.mark.parametrize("level", ["none", "reference", "tags"])
def test_direct_program_inputs(monkeypatch, tags_file, level):
    monkeypatch.setattr(direct, "load_records", lambda sid: RECORDS)
    program = direct.DirectAnswerProgram(knowledge=level, tags_file=tags_file)
    program.answer = _Fake()
    pred = program(scenario_id="1", question="How many work orders mention a failed pump? Return a single integer.")
    seen = program.answer.seen
    assert pred.answer == "1" and pred.counted_ids_complete is False
    assert ("FailedState" in seen["work_orders"]) == (level == "tags")
    assert (seen["reference"] == direct.NOT_PROVIDED) == (level == "none")
    assert (seen["tag_guidance"] == direct.NOT_PROVIDED) == (level != "tags")


def test_direct_needs_tags_source():
    with pytest.raises(ValueError):
        direct.DirectAnswerProgram(knowledge="tags")


def test_run_cli_accepts_direct():
    from harness.run import _args, make_program
    args = _args(["--split", "val", "--program", "direct", "--task-model", "tokenrouter/x", "--name", "n",
                  "--tags-file", "t.json", "--direct-knowledge", "reference"])
    program = make_program(args)
    assert isinstance(program, direct.DirectAnswerProgram) and program.knowledge == "reference"
