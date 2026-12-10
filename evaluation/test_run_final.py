import json

import pytest

from evaluation import run_final, scenario
from harness import run
from profiling.serving_bench import HARNESS_FLAGS, TASK_MODELS

BASE = ["--task-model", TASK_MODELS["vllm"], "--name", "signoff"]
CHAMPION = [
    *BASE, *HARNESS_FLAGS, "--threads", "4", "--a3-context-cap",
    "--a5-phase-caps", "--vllm-single-attempt",
]


def test_default_delegation_keeps_harness_defaults(monkeypatch):
    def invoke(argv):
        assert scenario._FINAL
        args = run._args(argv)
        assert args.split == "test"
        assert not (args.a5_phase_caps or args.a3_context_cap or args.vllm_single_attempt
                    or args.record_input_digests)
        assert (args.program, args.threads, args.repeats, args.max_tokens) == ("per_question", 2, 1, 16000)

    monkeypatch.setattr(run, "main", invoke)
    run_final.main(BASE)
    assert not scenario._FINAL


@pytest.mark.parametrize("argv", [["--split=train"], ["--train-smoke"], ["--train-smoke", "--ids", "1,1"],
                                  ["--hourly-vm-usd", "nan"], ["--hourly-vm-usd", "1", "--ids", "1"]])
def test_invalid_wrapper_options_stop_before_harness(monkeypatch, argv):
    monkeypatch.setattr(run, "main", lambda *a, **kw: pytest.fail("harness must stay closed"))
    with pytest.raises(SystemExit):
        run_final.main([*BASE, *argv])
    assert not scenario._FINAL


@pytest.mark.parametrize(("engine_tokens", "parity"), [(18, True), (17, False), (None, False)])
def test_smoke_uses_champion_and_writes_aggregate(monkeypatch, tmp_path, engine_tokens, parity):
    monkeypatch.setenv("HARNESS_OUT_DIR", str(tmp_path))
    path = tmp_path / "signoff"

    def invoke(argv, *, on_complete):
        assert not scenario._FINAL
        args = run._args(argv)
        assert (args.split, args.ids, args.threads, args.repeats) == ("train", "51,10", 4, 1)
        assert all((args.a3_context_cap, args.a5_phase_caps, args.vllm_single_attempt, args.record_input_digests))
        rows = [
            dict(closeness=.8, strict=False, output_tokens=7, finish_reasons={"length": 1},
                 a5_compaction_count={"truncated": 1}, preflight_errors=[],
                 client_timeouts=0, client_connection_errors=0, answer="private"),
            dict(closeness=1, strict=True, output_tokens=11, finish_reasons={"stop": 2},
                 a5_compaction_count={"truncated": 0}, preflight_errors=[],
                 client_timeouts=0, client_connection_errors=0, answer="private"),
        ]
        for row in rows:
            on_complete(row)
        (path / "summary.jsonl").write_text("\n".join(map(json.dumps, rows)))
        (path / "batch_timing.json").write_text(json.dumps({"seconds": 36}))
        if engine_tokens is not None:
            (path / "vllm_metrics.json").write_text(json.dumps({"generation_tokens": engine_tokens, "preemptions": 0}))

    monkeypatch.setattr(run, "main", invoke)
    argv = [*CHAMPION, "--train-smoke", "--ids", "51,10", "--hourly-vm-usd", "2"]
    if parity:
        run_final.main(argv)
    else:
        with pytest.raises(SystemExit, match="parity failed"):
            run_final.main(argv)
    telemetry = (path / "signoff_telemetry.json").read_text()
    report = json.loads(telemetry)
    assert "private" not in telemetry
    assert report["scored"] == report["completed_no_error"] == 2
    assert report["client_out_tokens"] == 18 and report["engine_out_tokens"] == engine_tokens
    assert report["output_token_parity"] is parity
    assert report["active_wall_clock_s"] == 36
    assert report["estimated_active_compute_usd"] == .02
    assert report["estimated_active_compute_usd_per_error_free_question"] == .01
    assert report["finish_reasons"] == {"length": 1, "stop": 2}
    assert report["a5_compaction_count"] == {"truncated": 1}
    assert report["exact"] == 1 and report["closeness"] == .9
    with pytest.raises(FileExistsError):
        run_final.main(argv)
