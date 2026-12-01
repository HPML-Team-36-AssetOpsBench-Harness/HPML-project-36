import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading

import pytest

from profiling import serving_bench


def test_endpoint_preflight_uses_local_generation_and_metrics(monkeypatch):
    class FakeVllm(BaseHTTPRequestHandler):
        tokens = 0

        def reply(self, body, content_type="application/json"):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(body.encode())

        def do_GET(self):
            if self.path == "/metrics":
                self.reply(f"vllm:generation_tokens_total {self.tokens}\n", "text/plain")
            elif self.path == "/version":
                self.reply('{"version":"0.22.0+cu129"}')
            elif self.path == "/v1/models":
                self.reply('{"data":[{"id":"qwen3.5-9b","max_model_len":65536}]}')
            else:
                self.send_error(404)

        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert payload["chat_template_kwargs"] == {"enable_thinking": False}
            assert payload["temperature"] == 0
            type(self).tokens += 1
            self.reply('{"choices":[{"message":{"content":"READY"}}],"usage":{"completion_tokens":1}}')

    with ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            monkeypatch.setenv("VLLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
            serving_bench.smoke_endpoint("base")
            monkeypatch.setenv("VLLM_BASE_URL", f"http://127.0.0.1:{server.server_port}")
            with pytest.raises(ValueError, match="ending in /v1"):
                serving_bench.check_server("base")
        finally:
            server.shutdown()
            thread.join()


def test_paired_csv_checks_inputs_and_distinguishes_attempted_throughput(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HARNESS_OUT_DIR", str(tmp_path))
    meta = {
        "stage": "train", "ids": ["51", "10"], "harness_revision": "abc", "harness_diff_sha256": "diff",
        "harness_flags": ["--reasoning", "off"], "scorer_revision": "def", "tags_sha256": "tags",
        "examples_sha256": "examples", "threads": 1, "cache_state": "disabled", "preset": "base",
        "backend": "vllm",
    }
    rows = [
        {"scenario_id": "51", "rep": 0, "seconds": 2, "input_tokens": 12, "output_tokens": 4,
         "closeness": 0.5, "strict": False, "error": "invalid code", "calls": 2,
         "max_observed_context_tokens": 16, "client_timeouts": 1, "client_connection_errors": 0},
        {"scenario_id": "10", "rep": 0, "seconds": 4, "input_tokens": 20, "output_tokens": 12,
         "closeness": 1.0, "strict": True, "calls": 1,
         "max_observed_context_tokens": 32, "client_timeouts": 0, "client_connection_errors": 0},
    ]

    def save(name, values):
        folder = tmp_path / name
        folder.mkdir()
        files = {
            "serving_run.json": meta,
            "batch_timing.json": {"seconds": 6, "started_at": 1, "ended_at": 7},
            "vllm_metrics.json": {"generation_tokens": 20, "requests": 4, "preemptions": 0,
                                  "queue_s": {"mean": 0.00002, "p50": 0.15}},
            "input_digests.json": {"51": "abc", "10": "def"},
        }
        for file, value in files.items():
            (folder / file).write_text(json.dumps(value), encoding="utf-8")
        (folder / "summary.jsonl").write_text("\n".join(map(json.dumps, values)), encoding="utf-8")
        (folder / "gpu.csv").write_text(
            "timestamp, memory.used [MiB]\n1970/01/01 00:00:02.000, 20\n1970/01/01 00:00:09.000, 30\n",
            encoding="utf-8",
        )

    save("base", rows)
    save("optimized", [rows[1] | {"scenario_id": "51"}, rows[1]])
    args = argparse.Namespace(names=["base", "optimized"], actual_costs=None, hourly_vm_usd=0.9)
    serving_bench.report(args)
    baseline, optimized = csv.DictReader(io.StringIO(capsys.readouterr().out))
    assert float(baseline["Attempted questions/min"]) == 20
    assert float(baseline["Questions/min"]) == 10
    assert float(baseline["Est. compute USD/q"]) == pytest.approx(0.9 * 6 / 3600)
    assert baseline["flagged"] == "True"
    assert baseline["completed_questions"] == "1"
    assert baseline["calls_per_q"] == "1.5"
    assert baseline["client_out_tokens"] == "16"
    assert float(baseline["engine_out_tokens"]) == 20
    assert baseline["max_observed_context_tokens"] == "32"
    assert baseline["client_timeouts"] == "1"
    assert optimized["paired_w_t_l"] == "1/1/0"
    assert float(baseline["Server output tok/s"]) == pytest.approx(20 / 6)
    assert float(baseline["Queue mean s"]) == pytest.approx(0.00002)
    assert float(baseline["Queue p50 s"]) == pytest.approx(0.15)
    assert int(baseline["Server preemptions"]) == 0
    assert float(baseline["GPU peak MiB"]) == 20
    assert baseline["Exact"] == "1/2"
    assert float(optimized["Paired Δ Closeness"]) == 0.25
    assert float(optimized["Paired Δ Exact pp"]) == 50
    args.json = True
    serving_bench.report(args)
    from profiling import experiment_ledger

    artifacts = json.loads(capsys.readouterr().out)
    ledger_row = experiment_ledger.measurement(artifacts, "base")
    assert ledger_row["exact_match"] == "1/2" and ledger_row["total_out_tokens"] == 16

    (tmp_path / "optimized" / "input_digests.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="input mismatch"):
        serving_bench.report(args)


def test_warm_run_uses_measured_cold_batch(tmp_path, monkeypatch):
    from harness import examples

    monkeypatch.setenv("HARNESS_OUT_DIR", str(tmp_path))
    monkeypatch.setattr(examples, "load_pool", lambda _: [("8", "q", "code")] * 3)
    monkeypatch.setattr(serving_bench, "git", lambda *_: "")
    monkeypatch.setattr(serving_bench, "assetopsbench_dir", lambda: tmp_path)
    monkeypatch.setattr(serving_bench.subprocess, "run", lambda *args, **kwargs: argparse.Namespace(returncode=0))
    counters = {"generation_tokens": 0, "prefix_queries": 0, "requests": 0}
    monkeypatch.setattr(serving_bench, "check_server", lambda _: {})
    monkeypatch.setattr(serving_bench.vllm_metrics, "workload_counters", lambda _: counters)
    tags = tmp_path / "tags.json"
    tags.write_text("{}", encoding="utf-8")
    args = argparse.Namespace(backend="vllm", preset="prefix", cache_state="cold", stage="smoke",
                              tags_file=tags, examples_run="frozen", threads=1, name="cold", primed_by=None)
    serving_bench.run(args)
    cold = tmp_path / "cold"
    (cold / "summary.jsonl").write_text(
        "\n".join(json.dumps({"scenario_id": sid, "calls": 1}) for sid in ("51", "10")), encoding="utf-8",
    )
    counters.update(generation_tokens=20, prefix_queries=100, requests=2)
    (cold / "vllm_metrics.json").write_text(json.dumps({"workload_after": counters}), encoding="utf-8")
    warm = argparse.Namespace(**(vars(args) | {"cache_state": "warm", "name": "warm", "primed_by": "cold"}))
    serving_bench.run(warm)
    assert serving_bench.read_json(tmp_path / "warm" / "serving_run.json")["primed_by"] == "cold"
    counters["requests"] += 1
    warm.name = "contaminated"
    with pytest.raises(ValueError, match="same idle prefix-enabled server"):
        serving_bench.run(warm)


def test_train_ids_default_explicit_and_rejects_held_out():
    pilot = serving_bench.train_ids(None)
    assert pilot == [str(i) for i in serving_bench.read_json(serving_bench.REPO_ROOT / "splits/splits.json")["forced_train"]]
    assert serving_bench.train_ids("11, 17,20") == ["11", "17", "20"]
    with pytest.raises(ValueError, match="training scenarios only"):
        serving_bench.train_ids("11,5")  # 5 is a validation scenario
    with pytest.raises(ValueError, match="duplicates"):
        serving_bench.train_ids("11,11")
