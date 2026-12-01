import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

from harness import run as harness
from profiling import checkpoints, serving_bench


def test_completed_question_is_saved_before_slow_question_and_score_only_resume(tmp_path, monkeypatch):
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
    params = {"ids": ["1", "2"], "backend": "api"}
    argv = ["--split", "train", "--task-model", "dummy", "--threads", "2", "--record-input-digests"]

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
    assert coverage["resumed"] and coverage["wall_clock_s"] is None
    assert coverage["engine_out_tokens"] is None and not server
    with pytest.raises(ValueError, match="already has a finalized result"):
        run(True)
    with pytest.raises(ValueError, match="does not match"):
        checkpoints.run_checkpointed(path, params | {"backend": "vllm"}, argv, resume=True, preflight=lambda: None)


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
