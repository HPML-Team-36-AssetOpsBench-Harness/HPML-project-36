import json
import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep, time
from types import SimpleNamespace

import pytest

from harness import run as harness
from profiling import checkpoints, serving_bench


@pytest.mark.parametrize("backend", ["api", "vllm"])
def test_completed_question_is_saved_before_slow_question_and_score_only_resume(tmp_path, monkeypatch, backend):
    monkeypatch.setenv("HARNESS_OUT_DIR", str(tmp_path))
    monkeypatch.setattr(harness, "load_split", lambda _: ["1", "2"])
    monkeypatch.setattr(harness, "load_records", lambda sid: [{"number": sid}])
    monkeypatch.setattr(harness, "load_scenario", lambda sid, **_: SimpleNamespace(question=sid, ground_truth=sid))

    attempts = []
    release = Event()
    preflights = []
    should_interrupt = True

    def run_one(sid, rep, args, run_dir, *, telemetry, question):
        assert telemetry and sid == question
        assert checkpoints.read_json(run_dir / "batch_start.json")["started_at"] <= time()
        attempts.append(sid)
        if sid == "1" and should_interrupt:
            if not release.wait(5):
                raise AssertionError("test did not observe checkpoint while the first question was blocked")
            raise KeyboardInterrupt
        return {"scenario_id": sid, "rep": rep, "answer": sid, "seconds": 1,
                "calls": 1, "input_tokens": 10, "output_tokens": 3,
                "cache_read_tokens": 0, "cache_write_tokens": 0}

    def scores(pairs):
        assert pairs == [("1", "1"), ("2", "2")]
        return [{"strict": True, "closeness": 1, "within_1": True, "keys": 1}] * 2

    monkeypatch.setattr(harness, "run_one", run_one)
    monkeypatch.setattr(harness, "official_scores", scores)
    monkeypatch.setattr(harness, "summarize", lambda value: value)
    monkeypatch.setattr(harness, "report", lambda *args: "test")
    path = tmp_path / "pair"
    params = {"ids": ["1", "2"], "backend": backend}
    model = "vllm/dummy" if backend == "vllm" else "dummy"
    argv = ["--split", "train", "--task-model", model, "--threads", "2", "--record-input-digests"]

    def snapshot():
        if should_interrupt and attempts:
            raise OSError("request tunnel dropped")
        return {"time": time(), "metrics": {
            "process_start_time_seconds": 100 if should_interrupt else 101,
            "vllm:generation_tokens_total": 7 if attempts.count("1") == 2 else 0,
            "vllm:num_requests_running": 0,
            "vllm:num_requests_waiting": 0,
        }}

    monkeypatch.setattr(harness.vllm_metrics, "snapshot", snapshot)

    def run(resume):
        checkpoints.run_checkpointed(path, params, argv, resume=resume,
                                     preflight=lambda: preflights.append(True))

    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(run, False)
        try:
            saved = path / "records/2.json"
            deadline = monotonic() + 4
            while not saved.is_file() and monotonic() < deadline:
                sleep(0.01)
            assert json.loads(saved.read_text())["scenario_id"] == "2"
            assert not (path / "records/1.json").exists()
        finally:
            release.set()
        with pytest.raises(KeyboardInterrupt):
            first.result()

    should_interrupt = False
    monkeypatch.setattr(harness, "official_scores", lambda _: pytest.fail("scorer interrupted"))
    with pytest.raises(pytest.fail.Exception, match="scorer interrupted"):
        run(True)
    assert (path / "records/1.json").is_file()

    monkeypatch.setattr(harness, "official_scores", scores)
    run(True)
    latest, server, coverage = checkpoints.measurement(path)
    rows = [json.loads(line) for line in (latest / "summary.jsonl").read_text().splitlines()]
    assert [row["scenario_id"] for row in rows] == ["1", "2"]
    assert [row["closeness"] for row in rows] == [1, 1]
    assert attempts.count("1") == 2 and attempts.count("2") == 1
    assert len(preflights) == 2  # The score-only resume needs no server.
    assert coverage["resumed"] and coverage["wall_clock_s"] is not None
    sessions = coverage["sessions"]
    assert [s["pending"] for s in sessions] == [2, 1, 0]
    assert coverage["wall_clock_s"] == sum(s["timing"]["seconds"] for s in sessions[:2])
    assert not (latest / "batch_start.json").exists()
    assert coverage["engine_out_tokens"] is None and not server
    if backend == "vllm":
        assert coverage["observed_engine_out_tokens"] == 7
        raw = tmp_path / "first.prom"
        raw.write_text("process_start_time_seconds 100\nvllm:generation_tokens_total 11\n"
                       "vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n")
        checkpoints.recover_metrics(path, "session-0000", raw)
        assert checkpoints.measurement(path)[2]["engine_out_tokens"] == 18
    with pytest.raises(ValueError, match="already has a finalized result"):
        run(True)
    with pytest.raises(ValueError, match="does not match"):
        checkpoints.run_checkpointed(path, params | {"backend": "other"}, argv, resume=True, preflight=lambda: None)


def test_full_train_mode_resolves_entire_train_split(tmp_path, monkeypatch):
    from harness import examples

    monkeypatch.setenv("HARNESS_OUT_DIR", str(tmp_path))
    monkeypatch.setattr(serving_bench, "assetopsbench_dir", lambda: tmp_path)
    monkeypatch.setattr(serving_bench, "git", lambda *_: "mock" if _[-1] == "HEAD" else "")
    monkeypatch.setattr(examples, "load_pool", lambda _: [(str(i), "q", "code") for i in range(4)])
    monkeypatch.setattr(serving_bench, "check_server", lambda _: {"metrics": {}})
    tags = tmp_path / "tags.json"
    tags.write_text("{}")
    seen = {}

    def fake_checkpoint(path, params, argv, *, resume, preflight):
        seen.update(params)
        preflight()
        assert argv[argv.index("--ids") + 1].split(",") == params["ids"]

    monkeypatch.setattr(checkpoints, "run_checkpointed", fake_checkpoint)
    monkeypatch.setattr("sys.argv", [
        "serving_bench", "run", "--backend", "vllm", "--stage", "train-full", "--preset", "base",
        "--cache-state", "disabled", "--threads", "4", "--name", "r0", "--tags-file", str(tags),
        "--examples-run", "fake", "--checkpoint",
    ])
    serving_bench.main()
    assert len(seen["ids"]) == len(set(seen["ids"])) == 32
    assert seen["threads"] == 4


@pytest.mark.parametrize("terminal", ["valid", "reset", "busy", "missing", "regressed", "stale"])
def test_recover_idle_loopback_metrics_for_same_session(tmp_path, terminal):
    run_dir = tmp_path / "run"
    session = run_dir / "session-0000"
    session.mkdir(parents=True)
    checkpoints.atomic_json(session / "session.json", {"pending": 1, "resumed": False})
    checkpoints.atomic_json(session / "batch_start.json", {
        "started_at": 1,
        "server": {"time": 1, "metrics": {"process_start_time_seconds": 100,
                                          "vllm:generation_tokens_total": 10}},
    })
    checkpoints.atomic_json(session / "batch_timing.json", {"seconds": 2, "started_at": 1, "ended_at": 3})
    checkpoints.atomic_json(run_dir / "latest_session.json", {"name": session.name, "complete": True})
    raw = tmp_path / "loopback.prom"
    raw.write_text(
        f"process_start_time_seconds {101 if terminal == 'reset' else 100}\n"
        f"vllm:generation_tokens_total {5 if terminal == 'regressed' else 25}\n"
        f"vllm:num_requests_running {int(terminal == 'busy')}\n"
        + ("" if terminal == "missing" else "vllm:num_requests_waiting 0\n")
    )
    if terminal == "stale":
        os.utime(raw, (2, 2))
    if terminal != "valid":
        with pytest.raises(ValueError):
            checkpoints.recover_metrics(run_dir, session.name, raw)
        assert checkpoints.measurement(run_dir)[2]["engine_out_tokens"] is None
        return

    checkpoints.recover_metrics(run_dir, session.name, raw)
    assert checkpoints.measurement(run_dir)[2]["engine_out_tokens"] == 15
    original = (session / "vllm_metrics.json").read_bytes()
    raw.write_text(raw.read_text().replace("tokens_total 25", "tokens_total 35"))
    checkpoints.recover_metrics(run_dir, session.name, raw)
    assert (session / "vllm_metrics.json").read_bytes() == original


def test_session_with_invalid_elapsed_time_is_excluded(tmp_path):
    for i, elapsed in enumerate((5, -1)):
        session = tmp_path / f"session-{i:04d}"
        session.mkdir()
        checkpoints.atomic_json(session / "session.json", {"pending": 1, "resumed": bool(i)})
        checkpoints.atomic_json(session / "batch_timing.json", {
            "started_at": i * 30, "ended_at": i * 30 + 5, "seconds": elapsed,
        })
        checkpoints.atomic_json(session / "vllm_metrics.json", {"generation_tokens": 15 + i})
    checkpoints.atomic_json(tmp_path / "latest_session.json", {"name": session.name, "complete": True})
    _, server, coverage = checkpoints.measurement(tmp_path)
    assert not server
    assert coverage["wall_clock_s"] is None
    assert coverage["observed_wall_clock_s"] == 5
    assert coverage["engine_out_tokens"] == 31


def test_pre_submission_failure_is_not_counted_as_work(tmp_path):
    failed = tmp_path / "session-0000"
    finished = tmp_path / "session-0001"
    for session in (failed, finished):
        session.mkdir()
        checkpoints.atomic_json(session / "session.json", {
            "pending": 1, "resumed": session == finished, "batch_start_required": True,
        })
    checkpoints.atomic_json(finished / "batch_start.json", {"started_at": 16})
    checkpoints.atomic_json(finished / "batch_timing.json", {"seconds": 6, "started_at": 16, "ended_at": 22})
    checkpoints.atomic_json(finished / "vllm_metrics.json", {"generation_tokens": 12})
    checkpoints.atomic_json(tmp_path / "latest_session.json", {"name": finished.name, "complete": True})
    _, _, coverage = checkpoints.measurement(tmp_path)
    assert coverage["resumed"] and coverage["wall_clock_s"] == 6
    assert coverage["engine_out_tokens"] == 12
