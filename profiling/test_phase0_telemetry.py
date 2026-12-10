import csv
import json
from io import BytesIO
from types import SimpleNamespace

import dspy
import pytest
from dspy.utils.dummies import DummyLM
from dspy.utils.exceptions import LMTimeoutError

from profiling import experiment_ledger, serving_replay, vllm_metrics
from profiling.question_metrics import QuestionMetrics


def test_question_metrics_tracks_predictor_and_per_response_context():
    lm = DummyLM([{"reasoning": "finite", "aggregation_code": "result"}])
    lm.calls = 0
    lm.output_tokens = 0
    observer = QuestionMetrics(lm)
    with dspy.context(lm=lm, callbacks=[observer]):
        dspy.ChainOfThought("question -> aggregation_code")(question="example")
    lm.history.extend([
        {"usage": {"prompt_tokens": 18, "completion_tokens": 2},
         "response": SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop")])},
        {"usage": {"prompt_tokens": 5, "completion_tokens": 7},
         "response": SimpleNamespace(choices=[SimpleNamespace(finish_reason="length")])},
    ])
    observer.on_lm_end("id", None, LMTimeoutError("synthetic"))

    result = observer.summary()
    assert set(result["phases"]) == {"aggregation_code"}
    assert result["per_call_context_tokens"] == [0, 20, 12]
    assert result["responses"][-1] == {"input_tokens": 5, "output_tokens": 7, "finish_reason": "length"}
    assert result["max_observed_context_tokens"] == 20
    assert result["finish_reasons"]["length"] == 1
    assert result["client_timeouts"] == 1


def test_mtp_histogram_and_counter_reset():
    before = {"time": 0, "metrics": {"process_start_time_seconds": 100}}
    after = {"time": 1, "metrics": vllm_metrics.parse("""
process_start_time_seconds 100
vllm:spec_decode_num_drafts_total 4
vllm:spec_decode_num_draft_tokens_total 8
vllm:spec_decode_num_accepted_tokens_total 6
vllm:request_success_total{finished_reason="length"} 1
vllm:request_time_per_output_token_seconds_bucket{le="0.05"} 0
vllm:request_time_per_output_token_seconds_bucket{le="0.1"} 1
vllm:request_time_per_output_token_seconds_bucket{le="+Inf"} 1
vllm:request_time_per_output_token_seconds_count 1
vllm:request_time_per_output_token_seconds_sum 0.06
""")}
    metrics = vllm_metrics.diff(before, after)
    assert metrics["mtp_mean_accept"] == 1.5
    assert metrics["spec_acceptance"] == 0.75
    assert metrics["tpot_s"]["p95"] == pytest.approx(0.0975)
    assert metrics["finish_reasons"] == {"length": 1}
    after["metrics"]["process_start_time_seconds"] = 110
    with pytest.raises(vllm_metrics.CounterReset):
        vllm_metrics.diff(before, after)


@pytest.mark.parametrize(("preset", "concurrency", "draft"), (("base", 1, 0), ("mtp-no-prefix", 4, 2)))
def test_replay_presets_and_ledger(preset, concurrency, draft, tmp_path, monkeypatch):
    snap = {"time": 0, "url": "http://127.0.0.1:1", "metrics": {}}
    completed = {"vllm:generation_tokens_total": 2, "vllm:request_success_total": 1,
                 "vllm:spec_decode_num_draft_tokens_total": draft, "vllm:num_preemptions_total": 0}
    snapshots = iter([snap, snap | {"time": 1, "metrics": completed}])
    preflights = []

    def check(name, length):
        preflights.append((name, length))
        return next(snapshots)

    def open_request(request, timeout):
        assert json.loads(request.data) == {"ignore_eos": True, "min_tokens": 2, "max_tokens": 2}
        return BytesIO(b'{"choices":[{"finish_reason":"length"}],'
                       b'"usage":{"prompt_tokens":10,"completion_tokens":2}}')

    monkeypatch.setattr(serving_replay.serving_bench, "check_server", check)
    monkeypatch.setattr(serving_replay, "build_opener", lambda _: SimpleNamespace(open=open_request))
    monkeypatch.setattr(serving_replay, "perf_counter", iter([2, 2, 3, 4]).__next__)
    result = serving_replay.replay(
        [{"ignore_eos": True, "min_tokens": 2, "max_tokens": 2}],
        2, preset=preset, concurrency=concurrency, max_model_len=32768, hourly_vm_usd=3.6,
        mtp_steps=1 if draft else 0,
    )
    assert preflights == [(preset, 32768)] * 2
    assert result["prefix_cache"] is False
    assert result["concurrency"] == concurrency
    assert result["max_observed_context_tokens"] == 12
    assert result["est_cost_per_1k_out_tokens"] == pytest.approx(1)
    assert result["client_out_tokens"] == result["engine_out_tokens"] == 2

    ledger = tmp_path / "ledger.csv"
    ledger.write_text(",".join(experiment_ledger.FIELDS) + "\n")
    row = experiment_ledger.measurement(result, "test") | {"run_id": "test", "verdict": "offline-test"}
    experiment_ledger.append(ledger, row)
    with ledger.open() as handle:
        entry, = csv.DictReader(handle)
    assert entry["wall_clock_s"] == "2"
    assert entry["total_out_tokens"] == "2.0"
    assert entry["closeness"] == ""
    with pytest.raises(ValueError, match="already recorded"):
        experiment_ledger.append(ledger, row)
