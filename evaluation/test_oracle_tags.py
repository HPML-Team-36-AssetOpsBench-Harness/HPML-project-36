"""Offline tests for the oracle tag converter and the tag/understanding error split (synthetic data)."""

import json

import pytest

from evaluation import oracle_tags, tag_attribution
from harness.label_once import load_tags_file

GOLD = [
    {"text": "replace broken pump", "tokens": ["replace", "broken", "pump"],
     "entities": [{"start": 0, "end": 1, "type": "Activity/MaintenanceActivity/Replace"},
                  {"start": 1, "end": 2, "type": "State/UndesirableState/FailedState"},
                  {"start": 2, "end": 3, "type": "PhysicalObject/GeneratingObject/LiquidFlowGeneratingObject"}],
     "relations": [{"head": 0, "tail": 2, "type": "hasParticipant/hasPatient"},
                   {"head": 1, "tail": 2, "type": "hasParticipant/hasPatient"}]},
    {"text": "engine oil leaking", "tokens": ["engine", "oil", "leaking"],
     "entities": [{"start": 0, "end": 1, "type": "PhysicalObject/DrivingObject/CombustionEngine"},
                  {"start": 1, "end": 2, "type": "PhysicalObject/Substance/Liquid"},
                  {"start": 2, "end": 3, "type": "Process/UndesirableProcess"},
                  {"start": 0, "end": 1, "type": "NotAClass"}],
     "relations": [{"head": 2, "tail": 1, "type": "hasParticipant/hasPatient"}]},
]
RECORDS = [{"wonum": "WO1", "description": "Replace broken pump."},
           {"wonum": "WO2", "description": "ENGINE  oil leaking"},
           {"wonum": "WO3", "description": "a note nobody annotated"}]


def test_build_maps_classes_relations_and_unmatched():
    out = oracle_tags.build(GOLD, RECORDS)
    assert out["matched"] == 2 and out["untagged"] == ["WO3"] and out["end_inclusive"] is False
    t1 = out["tags"]["WO1"]
    assert [a["class"] for a in t1["activities"]] == ["Replace"]
    assert [s["class"] for s in t1["states"]] == ["FailedState"]
    assert t1["objects"][0]["text"] == "pump" and t1["objects"][0]["class"].endswith("LiquidFlowGeneratingObject")
    assert {(r["head"]["text"], r["type"], r["tail"]["text"]) for r in t1["relations"]} == {
        ("replace", "hasPatient", "pump"), ("broken", "hasPatient", "pump")}
    t2 = out["tags"]["WO2"]
    assert [p["class"] for p in t2["processes"]] == ["UndesirableProcess"]
    assert out["entities_in"] == 7 and out["entities_kept"] == 6  # the unknown class is dropped


def test_end_inclusive_detection():
    gold = [{"text": "pump", "tokens": ["pump"],
             "entities": [{"start": 0, "end": 0, "type": "PhysicalObject/GeneratingObject/LiquidFlowGeneratingObject"}], "relations": []}]
    assert oracle_tags.end_inclusive(gold) is True
    out = oracle_tags.build(gold, [{"wonum": "W", "description": "pump"}])
    assert out["tags"]["W"]["objects"][0]["text"] == "pump"


def test_main_writes_a_file_the_harness_loads(monkeypatch, tmp_path):
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps(GOLD), encoding="utf-8")
    monkeypatch.setattr(oracle_tags, "out_dir", lambda: tmp_path)
    monkeypatch.setattr("harness.records.load_records", lambda sid: RECORDS[:2])
    oracle_tags.main(["--gold", str(gold), "--scenario", "1", "--out", str(tmp_path / "cache" / "oracle.json")])
    tags = load_tags_file(tmp_path / "cache" / "oracle.json")
    assert sorted(tags) == ["WO1", "WO2"]


def test_main_refuses_low_coverage_and_paths_outside_out_dir(monkeypatch, tmp_path):
    gold = tmp_path / "gold.json"
    gold.write_text(json.dumps(GOLD), encoding="utf-8")
    monkeypatch.setattr(oracle_tags, "out_dir", lambda: tmp_path / "out")
    monkeypatch.setattr("harness.records.load_records", lambda sid: RECORDS)
    with pytest.raises(SystemExit, match="HARNESS_OUT_DIR"):
        oracle_tags.main(["--gold", str(gold), "--scenario", "1", "--out", str(tmp_path / "x.json")])
    with pytest.raises(SystemExit, match="coverage"):
        oracle_tags.main(["--gold", str(gold), "--scenario", "1", "--out", str(tmp_path / "out" / "x.json")])
    assert not (tmp_path / "out" / "x.json").exists()


def _run(tmp_path, name, rows):
    d = tmp_path / name
    d.mkdir()
    d.joinpath("summary.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return d


def test_attribution_splits_error(tmp_path):
    pred = _run(tmp_path, "p", [{"scenario_id": "1", "rep": 0, "closeness": 0.4, "strict": False},
                                {"scenario_id": "1", "rep": 1, "closeness": 0.6, "strict": False},
                                {"scenario_id": "2", "rep": 0, "closeness": 0.5, "strict": False, "error": "x"}])
    orc = _run(tmp_path, "o", [{"scenario_id": "1", "rep": 0, "closeness": 1.0, "strict": True},
                               {"scenario_id": "2", "rep": 0, "closeness": 0.5, "strict": False},
                               {"scenario_id": "3", "rep": 0, "closeness": 0.9, "strict": False}])
    p = tag_attribution.per_scenario(tag_attribution.load_run(pred))
    o = tag_attribution.per_scenario(tag_attribution.load_run(orc))
    a = tag_attribution.attribute(p, o)
    assert a["scenarios"] == ["1", "2"] and a["only_one_run"] == ["3"]
    assert a["predicted"] == pytest.approx(0.5) and a["oracle"] == pytest.approx(0.75)
    assert a["tag_error"] == pytest.approx(0.25) and a["remaining_error"] == pytest.approx(0.25)
    assert a["tag_share"] == pytest.approx(0.5)
    assert (a["better"], a["worse"], a["same"]) == (1, 0, 1)
    assert a["errors_predicted"] == 1 and a["errors_oracle"] == 0
    text = tag_attribution.report(a, p, o, per_scenario_rows=True)
    assert "50.0%" in text and "| 1 | 0.500 | 1.000 | +0.500 |" in text
