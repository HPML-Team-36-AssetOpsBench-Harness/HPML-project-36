from hashlib import sha256
import json

import pytest

from profiling import phase3_report


def test_paired_comparison_uses_question_keys_and_tie_tolerance():
    def scores(values):
        return {(str(key), 0): {"closeness": value} for key, value in values}

    reference = scores([(1, 0.5), (2, 0.5), (3, 0.5)])
    candidate = scores([(3, 0.5 + 1e-13), (1, 0.8), (2, 0.4)])
    delta, counts = phase3_report.paired(candidate, reference)
    assert counts == "1/1/1"
    assert delta == pytest.approx((0.3 - 0.1) / 3)


def test_warm_startup_gate_requires_every_work_session(tmp_path):
    command = b"""vllm serve model --max-num-seqs 4 --speculative-config '{"method":"mtp","num_speculative_tokens":2}'"""
    command_hash = sha256(command).hexdigest()
    arm = "r0-a3-mtp-warm"
    work = [{"name": "session-0000"}, {"name": "session-0001"}]

    def write_startup(index, capacity):
        stem = tmp_path / f"{arm}-attempt-{index}"
        stem.with_suffix(".cmd").write_bytes(command)
        stem.with_suffix(".startup.json").write_text(json.dumps({
            "session": f"session-{index:04d}", "startup_kv_tokens": capacity,
        }))

    write_startup(0, 88473)
    with pytest.raises(ValueError, match="below-threshold"):
        phase3_report.startup_evidence(tmp_path, arm, work, command_hash)
    write_startup(1, 69999)
    with pytest.raises(ValueError, match="below-threshold"):
        phase3_report.startup_evidence(tmp_path, arm, work, command_hash)
    write_startup(1, 70321)
    assert phase3_report.startup_evidence(tmp_path, arm, work, command_hash) == (70321, 88473)
    with pytest.raises(ValueError, match="checkpoint manifest"):
        phase3_report.startup_evidence(tmp_path, arm, work, "mismatch")
