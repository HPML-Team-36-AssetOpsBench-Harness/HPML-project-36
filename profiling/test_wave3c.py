import json

import dspy
import pytest
from dspy.utils.exceptions import AdapterParseError

from common.adapter import StaticFirstAdapter
from common.lm import a5_attempt
from evaluation import scenario
from harness.label_once import CONCISE_WRITER_REASONING, LabelOnceProgram
from profiling.wave3c import startup_kv_tokens, train_gate


def test_a6_changes_only_writer_field_instructions():
    vanilla, concise = [
        LabelOnceProgram("fixture", explore_rounds=2, a5_phase_caps=True, a6_concise_writer=enabled)
        for enabled in (False, True)
    ]
    old, new = (p.write_code.predict.signature for p in (vanilla, concise))
    assert list(new.output_fields) == list(old.output_fields) == ["reasoning", "aggregation_code"]
    assert new.output_fields["reasoning"].annotation is old.output_fields["reasoning"].annotation is str
    assert new.instructions == old.instructions
    assert list(new.input_fields) == list(old.input_fields)
    assert vanilla.instruction_hash() != concise.instruction_hash()
    assert vanilla.explore.signature.equals(concise.explore.signature)
    adapter = StaticFirstAdapter()
    inputs = dict.fromkeys(old.input_fields, "fixture")
    old_prompt, new_prompt = (adapter.format(sig, [], inputs) for sig in (old, new))
    assert CONCISE_WRITER_REASONING in new_prompt[0]["content"]
    assert CONCISE_WRITER_REASONING not in old_prompt[0]["content"]
    for field in ("reasoning", "aggregation_code", "completed"):
        heading = f"[[ ## {field} ## ]]"
        assert new_prompt[0]["content"].count(heading) == old_prompt[0]["content"].count(heading) > 0


def test_fallback_counts_chat_failure_and_retains_fields():
    sig = dspy.ChainOfThought("question -> aggregation_code").predict.signature
    adapter = StaticFirstAdapter()
    adapter.parse_failures = [0]
    with pytest.raises(AdapterParseError):
        adapter.parse(sig, "missing fields")
    with a5_attempt("final_count"):
        fallback = adapter._make_json_adapter_fallback()
        parsed = fallback.parse(sig, '{"reasoning":"status maps to tag","aggregation_code":"fixture"}')
    assert parsed["aggregation_code"] == "fixture"
    assert adapter.parse_failures == [1]


def test_val_allowlist_without_combined_split(tmp_path, monkeypatch):
    monkeypatch.setattr(scenario, "SPLITS_FILE", tmp_path / "must-not-read")
    monkeypatch.setenv("HARNESS_OUT_DIR", str(tmp_path))
    for split, stage, ids in (("TRAIN", "train-full", range(1, 33)), ("VAL", "val", range(33, 46))):
        manifest = tmp_path / f"{split.lower()}.json"
        manifest.write_text(json.dumps({"stage": stage, "ids": list(ids)}))
        monkeypatch.setenv(f"HPML_{split}_ONLY_MANIFEST", str(manifest))
    assert len(scenario.load_split("train")) == 32
    assert len(scenario.load_split("val")) == 13
    with pytest.raises(PermissionError):
        scenario.load_split("test", allow_test=True)
    with pytest.raises(PermissionError):
        scenario.load_scenario("99", allow_test=True)


def test_promotion_accepts_either_token_threshold_and_matched_recovery():
    def row(writer, explore, retries=2, terminal=0):
        return {"attempted_questions": 32, "client_out_tokens": writer + explore,
                "predictor_output_tokens": {"aggregation_code": writer, "exploration_code": explore},
                "adapter_parse_failures": 1, "writer_python_parse_failures": 0,
                "writer_retries": retries, "terminal_gate_failures": terminal}

    base = row(100, 100)
    assert train_gate(base, row(75, 110), [-0.015] * 32)["promote"]
    assert train_gate(base, row(80, 90), [-0.015] * 32)["promote"]
    assert not train_gate(base, row(70, 90, retries=3), [0] * 32)["promote"]
    assert not train_gate(base, row(70, 90, terminal=1), [0] * 32)["promote"]
    assert not train_gate(base, row(70, 90), [-0.016] * 32)["promote"]


def test_startup_kv_capacity_requires_unique_log_line():
    assert startup_kv_tokens("INFO GPU KV cache size: 115,000 tokens\n") == 115000
    with pytest.raises(ValueError):
        startup_kv_tokens("")
    with pytest.raises(ValueError):
        startup_kv_tokens("GPU KV cache size: 115,000 tokens\nGPU KV cache size: 120,000 tokens")
