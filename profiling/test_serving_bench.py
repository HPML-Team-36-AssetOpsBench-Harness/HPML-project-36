import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading

import pytest

from profiling import serving_bench


@pytest.mark.parametrize("thinking_on", [False, True])
def test_endpoint_preflight_uses_local_generation_and_metrics(monkeypatch, thinking_on):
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
            message = {"content": "READY"}
            if thinking_on:
                assert "chat_template_kwargs" not in payload
                assert payload["temperature"] == 1
                message["reasoning"] = "A calculation."
            else:
                assert payload["chat_template_kwargs"] == {"enable_thinking": False}
                assert payload["temperature"] == 0
            type(self).tokens += 1
            self.reply(json.dumps({"choices": [{"message": message}], "usage": {"completion_tokens": 1}}))

    with ThreadingHTTPServer(("127.0.0.1", 0), FakeVllm) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            monkeypatch.setenv("VLLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
            serving_bench.smoke_endpoint("base", thinking_on=thinking_on)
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
         "closeness": 0.5, "strict": False, "error": "invalid code"},
        {"scenario_id": "10", "rep": 0, "seconds": 4, "input_tokens": 20, "output_tokens": 12,
         "closeness": 1.0, "strict": True},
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
    assert float(baseline["Server output tok/s"]) == pytest.approx(20 / 6)
    assert float(baseline["Queue mean s"]) == pytest.approx(0.00002)
    assert float(baseline["Queue p50 s"]) == pytest.approx(0.15)
    assert int(baseline["Server preemptions"]) == 0
    assert float(baseline["GPU peak MiB"]) == 20
    assert baseline["Exact"] == "1/2"
    assert float(optimized["Paired Δ Closeness"]) == 0.25
    assert float(optimized["Paired Δ Exact pp"]) == 50
    (tmp_path / "optimized" / "input_digests.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="input mismatch"):
        serving_bench.report(args)


def test_explicit_train_ids_preserve_order_and_reject_other_ids(monkeypatch):
    from evaluation import scenario

    def train_only(split):
        assert split == "train"
        return ["10", "51"]

    monkeypatch.setattr(scenario, "load_split", train_only)
    assert serving_bench.frozen_train_ids("51,10") == ["51", "10"]
    for invalid in ("10,10", "10,999", "10,", ""):
        with pytest.raises(ValueError, match="distinct IDs from the training split"):
            serving_bench.frozen_train_ids(invalid)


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
