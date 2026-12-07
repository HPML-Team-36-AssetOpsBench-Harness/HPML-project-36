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


def test_a5_flags_and_c8_launch_are_forwarded(tmp_path, monkeypatch):
    from evaluation import scenario
    from harness import examples

    monkeypatch.setenv("HARNESS_OUT_DIR", str(tmp_path))
    monkeypatch.setattr(scenario, "load_split", lambda split: ["42"])
    monkeypatch.setattr(examples, "load_pool", lambda _: [("8", "q", "code")] * 3)
    monkeypatch.setattr(serving_bench, "git", lambda *_: "")
    monkeypatch.setattr(serving_bench, "assetopsbench_dir", lambda: tmp_path)
    calls = []
    monkeypatch.setattr(serving_bench.checkpoints, "run_checkpointed",
                        lambda path, params, argv, **_: calls.append((params, argv)))
    launch = tmp_path / "launch.cmd"
    launch.write_text("vllm serve fixture --max-num-seqs 8 --max-model-len 32768", encoding="utf-8")
    tags = tmp_path / "tags.json"
    tags.write_text("{}", encoding="utf-8")
    args = argparse.Namespace(backend="vllm", preset="base", cache_state="disabled",
                              stage="train-full", tags_file=tags, examples_run="frozen",
                              threads=8, name="fixture", checkpoint=True,
                              server_command_file=launch, max_model_len=32768,
                              a5_phase_caps=True, a3_context_cap=False)
    with pytest.raises(ValueError, match="requires --a3-context-cap"):
        serving_bench.run(args)
    args.a3_context_cap = True
    serving_bench.run(args)
    params, argv = calls[0]
    assert "--a5-phase-caps" in params["harness_flags"]
    assert argv[argv.index("--threads") + 1] == "8"
    assert "--a5-phase-caps" in argv
    assert params["max_num_seqs"] == 8
    assert params["server_command_except_max_num_seqs_sha256"]


def test_a5_aggregates_private_errors_and_serving_observations(tmp_path, monkeypatch, capsys):
    from profiling import experiment_ledger

    monkeypatch.setenv("HARNESS_OUT_DIR", str(tmp_path))
    folder = tmp_path / "a5"
    folder.mkdir()
    files = {
        "serving_run.json": {
            "stage": "train", "ids": ["41", "42"], "harness_revision": "sha", "harness_diff_sha256": "diff",
            "harness_flags": ["--a5-phase-caps"], "scorer_revision": "def", "tags_sha256": "tags",
            "examples_sha256": "examples", "threads": 8, "cache_state": "disabled", "preset": "base",
            "backend": "vllm", "max_model_len": 32768,
        },
        "batch_timing.json": {"seconds": 6, "started_at": 1, "ended_at": 7},
        "vllm_metrics.json": {"generation_tokens": 8, "requests": 4, "preemptions": 1,
                             "queue_s": {"p95": 0.24, "count": 4}},
        "input_digests.json": {},
        "server_observation.json": {"peak_running": 7, "peak_waiting": 1, "startup_kv_tokens": 121638,
                                    "context_rejection_attempts": 0},
    }
    for filename, content in files.items():
        (folder / filename).write_text(json.dumps(content), encoding="utf-8")
    common = {"rep": 0, "seconds": 2, "input_tokens": 12, "output_tokens": 4, "closeness": 0.5,
              "strict": False, "calls": 2}
    rows = [
        common | {"scenario_id": "41", "error": "private terminal exception", "error_kind": "preflight",
                  "preflight_errors": ["private terminal exception"],
                  "a5_compaction_count": {"truncated": 2, "clean_stop_overflow": 1}},
        common | {"scenario_id": "42", "preflight_errors": ["private recovered exception"],
                  "a5_compaction_count": {"truncated": 1, "overflow": 2}},
    ]
    (folder / "summary.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    args = argparse.Namespace(names=["a5"], actual_costs=None, hourly_vm_usd=None, json=True)
    serving_bench.report(args)
    output = capsys.readouterr().out
    assert "private terminal exception" not in output
    assert "private recovered exception" not in output
    artifacts = json.loads(output)
    result = artifacts[0]
    assert result["terminal_preflight_failures"] == 1
    assert result["preflight_error_attempts"] == 2
    assert result["a5_compaction_count"] == {
        "truncated": 3, "ceiling": 0, "clean_stop_overflow": 1, "overflow": 2,
    }
    assert result["peak_running"] == 7
    assert result["peak_waiting"] == 1
    assert result["startup_kv_tokens"] == 121638
    assert result["queue_p95_s"] == 0.24 and result["queue_observations"] == 4
    ledger_row = experiment_ledger.measurement(artifacts, "a5")
    assert ledger_row["peak_running"] == 7
    assert json.loads(ledger_row["a5_compaction_count"]) == result["a5_compaction_count"]


def test_strict_pair_compares_only_the_requested_wave2c_lever(monkeypatch, capsys):
    flags = ["--vllm-single-attempt", "--a3-context-cap"]
    meta = {"Preset": "base", "Cache": "disabled", "Clients": 4, "runner_diff_sha256": "runner",
            "max_model_len": 32768, "resumed": False}
    normalized = "stable"
    signature = {"harness_flags": flags, "harness_revision": "same", "ids": ["42"],
                 "scorer_revision": "def", "vm": {"instance_id": "123"}, "server_command_sha256": "s4"}
    rows = {("42", 0): {"closeness": 1.0, "strict": True}}
    cases = {
        "base": (meta | {"Run": "base"}, rows, signature),
        "a5": (meta | {"Run": "a5", "max_num_seqs": 4,
                       "server_command_except_max_num_seqs_sha256": normalized}, rows,
               signature | {"harness_flags": [*flags, "--a5-phase-caps"]}),
        "c8": (meta | {"Run": "c8", "Clients": 8, "max_num_seqs": 8,
                       "server_command_except_max_num_seqs_sha256": normalized}, rows,
               signature | {"harness_flags": [*flags, "--a5-phase-caps"], "server_command_sha256": "s8"}),
    }
    monkeypatch.setattr(serving_bench, "report_row", lambda name, *_: cases[name])
    args = argparse.Namespace(names=["base", "a5"], actual_costs=None, hourly_vm_usd=None, json=True,
                              allow_a5_change=True)
    serving_bench.report(args)
    assert len(json.loads(capsys.readouterr().out)) == 2
    args.names = ["a5", "c8"]
    args.allow_a5_change = False
    args.compare_concurrency = True
    serving_bench.report(args)
    assert len(json.loads(capsys.readouterr().out)) == 2
    cases["c8"][0]["server_command_except_max_num_seqs_sha256"] = "drift"
    with pytest.raises(ValueError, match="input mismatch"):
        serving_bench.report(args)
    cases["c8"][0]["server_command_except_max_num_seqs_sha256"] = normalized
    cases["c8"][2]["scorer_revision"] = "drift"
    with pytest.raises(ValueError, match="input mismatch"):
        serving_bench.report(args)


def test_uniform_max_tokens_replaces_default_and_rejects_a3(tmp_path, monkeypatch):
    from evaluation import scenario
    from harness import examples

    monkeypatch.setenv("HARNESS_OUT_DIR", str(tmp_path))
    monkeypatch.setattr(scenario, "load_split", lambda split: ["42"])
    monkeypatch.setattr(examples, "load_pool", lambda _: [("8", "q", "code")] * 3)
    monkeypatch.setattr(serving_bench, "git", lambda *_: "")
    monkeypatch.setattr(serving_bench, "assetopsbench_dir", lambda: tmp_path)
    calls = []
    monkeypatch.setattr(serving_bench.checkpoints, "run_checkpointed",
                        lambda path, params, argv, **_: calls.append((params, argv)))
    tags = tmp_path / "tags.json"
    tags.write_text("{}", encoding="utf-8")
    args = argparse.Namespace(backend="vllm", preset="base", cache_state="disabled",
                              stage="val", tags_file=tags, examples_run="frozen",
                              threads=4, name="fixture", checkpoint=True,
                              max_model_len=65536, a3_context_cap=True, max_tokens=12288)
    with pytest.raises(ValueError, match="uniform-cap control"):
        serving_bench.run(args)
    args.a3_context_cap = False
    serving_bench.run(args)
    params, argv = calls[0]
    assert params["harness_flags"][params["harness_flags"].index("--max-tokens") + 1] == "12288"
    assert argv.count("--max-tokens") == 1
    assert argv[argv.index("--max-tokens") + 1] == "12288"
    assert serving_bench.HARNESS_FLAGS[serving_bench.HARNESS_FLAGS.index("--max-tokens") + 1] == "32000"
