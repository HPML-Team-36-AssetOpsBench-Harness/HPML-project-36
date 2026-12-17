import json

from profiling import wandb_ledger as wl


def row(**kw):
    base = {"run_id": "x", "track": "2", "serving_preset": "base", "concurrency": "4", "split": "val",
            "max_model_len": "32768", "step_name": "s", "resumed": "False", "harness_flags": "[]"}
    return base | kw


def test_roles_follow_recorded_configuration():
    r0 = json.dumps(["--max-tokens", "32000", "--vllm-single-attempt"])
    cap = json.dumps(["--max-tokens", "12288", "--vllm-single-attempt"])
    final = json.dumps(["--max-tokens", "32000", "--a3-context-cap", "--a5-phase-caps"])
    a6 = json.dumps(["--max-tokens", "32000", "--a3-context-cap", "--a5-phase-caps", "--a6-concise-writer"])
    assert wl.role(row(harness_flags=r0, max_model_len="65536")) == "baseline"
    assert wl.role(row(harness_flags=cap, max_model_len="65536")) == "ablation"
    assert wl.role(row(harness_flags=final)) == "optimized"
    assert wl.role(row(harness_flags=final, split="test")) == "optimized"
    assert wl.role(row(harness_flags=final, concurrency="8")) == "ablation"
    assert wl.role(row(harness_flags=a6)) == "ablation"
    assert wl.role(row(harness_flags=final, serving_preset="fp8-no-prefix")) == "ablation"
    assert wl.role(row(track="1", concurrency="1")) == "baseline"


def test_gpu_series_keeps_only_the_batch_window(tmp_path):
    gpu = tmp_path / "gpu.csv"
    gpu.write_text(
        "timestamp, utilization.gpu [%], memory.used [MiB], power.draw [W]\n"
        "2026/12/06 12:59:00.000, 0, 100, 20.0\n"
        "2026/12/06 13:00:00.000, 99, 22000, 71.9\n"
        "2026/12/06 13:00:01.000, 98, 22000, 71.8\n"
        "2026/12/06 14:00:00.000, 0, 22000, 28.0\n", encoding="utf-8")
    start = wl.datetime(2026, 12, 6, 13, 0, tzinfo=wl.timezone.utc).timestamp()
    points = wl.gpu_series(gpu, (start, start + 2))
    assert [p["gpu/t_s"] for p in points] == [0.0, 1.0]
    assert points[0]["gpu/utilization.gpu"] == 99 and points[1]["gpu/power.draw"] == 71.8


def test_batch_window_reads_run_final_layout(tmp_path):
    assert wl.batch_window(tmp_path) is None
    (tmp_path / "batch_timing.json").write_text('{"started_at": 1.0, "ended_at": 2.0}', encoding="utf-8")
    assert wl.batch_window(tmp_path) == (1.0, 2.0)


def test_records_file_is_valid():
    from profiling import wandb_records
    records = wandb_records.load(wandb_records.RECORDS)
    assert all(r["tags"][0] in ("baseline", "optimized", "ablation") and r["summary"] for r in records)


def test_gpu_series_reads_values_with_units(tmp_path):
    gpu = tmp_path / "gpu.csv"
    gpu.write_text("timestamp, utilization.gpu [%], memory.used [MiB]\n"
                   "2026/11/22 17:38:05.177, 24 %, 20166 MiB\n", encoding="utf-8")
    assert wl.gpu_series(gpu, None) == [{"gpu/t_s": 0.0, "gpu/utilization.gpu": 24, "gpu/memory.used": 20166}]
