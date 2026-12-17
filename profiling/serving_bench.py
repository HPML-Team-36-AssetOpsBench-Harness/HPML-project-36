"""Run and compare the fixed AssetOpsBench serving workload."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import mean
import subprocess
import sys
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from common.paths import REPO_ROOT, assetopsbench_dir, out_dir
from profiling import checkpoints, vllm_metrics

TASK_MODELS = {"api": "tokenrouter/qwen/qwen3.5-9b", "vllm": "vllm/qwen3.5-9b"}
VLLM_PRESETS = ("base", "prefix", "fp8", "fp8-no-prefix", "mtp", "mtp-no-prefix", "fp8-mtp",
                "mtp-fp8-kv", "selective-fp8-mtp-no-prefix")
PREFIX_OFF = ("base", "fp8-no-prefix", "mtp-no-prefix", "selective-fp8-mtp-no-prefix")
MTP_PRESETS = ("mtp", "mtp-no-prefix", "fp8-mtp", "mtp-fp8-kv", "selective-fp8-mtp-no-prefix")
A5_FLAG = "--a5-phase-caps"
A6_FLAG = "--a6-concise-writer"
A5_COMPACTION_REASONS = ("truncated", "ceiling", "clean_stop_overflow", "overflow")
SERVER_OBSERVATION_FIELDS = (
    "peak_running", "peak_waiting", "startup_kv_tokens", "priming_kv_tokens",
    "max_num_seqs", "context_rejection_attempts", "transport_rejection_attempts",
)
HARNESS_FLAGS = (
    "--program", "label_once", "--explore-rounds", "2", "--review-rounds", "0",
    "--repeats", "1", "--scheme-examples", "--tag-check", "--robust-code",
    "--worked-examples", "3", "--exact-samples", "--literal-check", "--helpers",
    "--temperature", "0", "--reasoning", "off", "--max-tokens", "32000",
    "--record-input-digests",
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_path(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError("run name must be a single filename")
    path = out_dir() / name
    if path.is_symlink():
        raise ValueError("run directory must not be a symlink")
    return path


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def runner_diff_sha256() -> str:
    return sha256(git(REPO_ROOT, "diff", "HEAD", "--", "profiling", "serving/vm").encode()).hexdigest()


def concurrency_command_signature(command: bytes) -> dict:
    argv = shlex.split(command.decode())
    option = "--max-num-seqs"
    if argv.count(option) != 1:
        raise ValueError("expected exactly one --max-num-seqs value in the server command")
    index = argv.index(option) + 1
    if index == len(argv) or not argv[index].isdigit() or int(argv[index]) <= 0:
        raise ValueError("expected a positive --max-num-seqs value in the server command")
    slots = int(argv[index])
    argv[index] = "<max-num-seqs>"
    return {
        "max_num_seqs": slots,
        "server_command_except_max_num_seqs_sha256": sha256(json.dumps(argv).encode()).hexdigest(),
    }


def check_server(preset: str, max_model_len: int = 65536) -> dict:
    endpoint = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
    url = urlsplit(endpoint)
    if (url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or url.path != "/v1" or url.query or url.fragment or url.username is not None):
        raise ValueError("VLLM_BASE_URL must be the local HTTP tunnel endpoint ending in /v1")
    snapshot = vllm_metrics.snapshot(endpoint.removesuffix("/v1"))
    if str(snapshot.get("version")).split("+")[0] != "0.22.0":
        raise ValueError("expected vLLM 0.22.0")
    if not any(model["id"] == "qwen3.5-9b" and model["max_model_len"] == max_model_len
               for model in snapshot.get("models", [])):
        raise ValueError(f"expected qwen3.5-9b with max_model_len {max_model_len}")
    cache = snapshot.get("cache_config") or {}
    enabled = cache.get("enable_prefix_caching")
    if enabled is not None and enabled.lower() != str(preset not in PREFIX_OFF).lower():
        raise ValueError("server prefix-cache setting does not match the preset")
    if preset == "mtp-fp8-kv" and cache.get("cache_dtype") not in {"fp8", "fp8_e4m3"}:
        raise ValueError("expected FP8 attention KV cache for mtp-fp8-kv")
    return snapshot


def smoke_endpoint(preset: str) -> None:
    before = check_server(preset)
    payload = {
        "model": "qwen3.5-9b", "messages": [{"role": "user", "content": "Reply with the word READY."}],
        "temperature": 0, "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.getenv('VLLM_API_KEY', 'EMPTY')}"}
    request = Request(before["url"] + "/v1/chat/completions", json.dumps(payload).encode(), headers)
    with urlopen(request, timeout=90) as response:
        result = json.load(response)
    if not result["choices"][0]["message"].get("content") or not result["usage"]["completion_tokens"]:
        raise ValueError("smoke response contains no generated answer")
    metrics = vllm_metrics.diff(before, check_server(preset))
    if (metrics.get("generation_tokens") or 0) <= 0:
        raise ValueError("generation was not reflected in /metrics")
    print("Model, generation and /metrics checks passed.")


def run(args: argparse.Namespace) -> None:
    from harness.examples import load_pool
    from evaluation.scenario import load_split

    if args.backend == "vllm" and args.preset == "api":
        raise ValueError("supply the active vLLM preset")
    if args.backend == "api" and (args.preset != "api" or args.cache_state != "provider"):
        raise ValueError("API runs require --preset api --cache-state provider")
    if args.backend == "vllm" and (
        args.cache_state not in (("disabled",) if args.preset in PREFIX_OFF else ("cold", "warm", "prime"))
    ):
        raise ValueError("cache label does not match the selected vLLM preset")
    checkpointed = getattr(args, "checkpoint", False) or getattr(args, "resume", False)
    if checkpointed and args.cache_state in {"prime", "warm"}:
        raise ValueError("checkpoint runs support disabled, cold or provider cache states")
    train_ids = getattr(args, "train_ids", None)
    max_model_len = getattr(args, "max_model_len", None)
    if max_model_len is not None and (args.backend != "vllm" or max_model_len <= 0):
        raise ValueError("--max-model-len requires a vLLM run and a positive length")
    split = "val" if args.stage == "val" else "train"
    if train_ids is not None:
        if args.stage != "train":
            raise ValueError("--train-ids requires --stage train")
        ids = train_ids.split(",")
        if len(set(ids)) != len(ids) or not set(ids) <= set(load_split("train")):
            raise ValueError("selected IDs must be unique Train questions")
    elif args.stage == "smoke":
        ids = ["51", "10"]
    elif args.stage == "profile":
        ids = ["51"]
    elif args.stage == "train":
        ids = [str(i) for i in read_json(REPO_ROOT / "splits/splits.json")["forced_train"]]
    else:
        ids = load_split(split)
    if args.backend == "api" and not all(os.getenv(key) for key in ("TOKENROUTER_API_KEY", "TOKENROUTER_BASE_URL")):
        raise ValueError("configure the approved TokenRouter credentials and endpoint")
    tags = args.tags_file.expanduser().resolve()
    if tags.is_relative_to(REPO_ROOT):
        raise ValueError("tags must live outside this repository")
    scorer = assetopsbench_dir()
    if git(scorer, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("use a clean scorer checkout so its revision identifies the scorer")
    pool = load_pool(args.examples_run)
    if any(sum(example[0] != sid for example in pool) < 3 for sid in ids):
        raise ValueError("frozen training example pool has fewer than three eligible examples")
    harness_flags = list(HARNESS_FLAGS)
    if getattr(args, "adaptive_explore", False):
        harness_flags.append("--adaptive-explore")
    if getattr(args, "vllm_single_attempt", False):
        if args.backend != "vllm":
            raise ValueError("--vllm-single-attempt requires the vLLM backend")
        harness_flags.append("--vllm-single-attempt")
    if getattr(args, "a3_context_cap", False):
        if args.backend != "vllm":
            raise ValueError("--a3-context-cap requires the vLLM backend")
        harness_flags.append("--a3-context-cap")
    max_tokens = getattr(args, "max_tokens", None)
    if max_tokens is not None:
        if getattr(args, "a3_context_cap", False):
            raise ValueError("--max-tokens is a uniform-cap control; do not combine it with --a3-context-cap")
        if max_tokens < 1:
            raise ValueError("--max-tokens must be positive")
        harness_flags[harness_flags.index("--max-tokens") + 1] = str(max_tokens)
    if getattr(args, "a5_phase_caps", False):
        if not getattr(args, "a3_context_cap", False):
            raise ValueError(f"{A5_FLAG} requires --a3-context-cap")
        if getattr(args, "adaptive_explore", False):
            raise ValueError(f"{A5_FLAG} requires normal two-round exploration")
        harness_flags.append(A5_FLAG)
    if getattr(args, "a6_concise_writer", False):
        if A5_FLAG not in harness_flags:
            raise ValueError(f"{A6_FLAG} requires {A5_FLAG}")
        harness_flags.append(A6_FLAG)
    params = {
        "stage": args.stage, "ids": ids, "backend": args.backend,
        "preset": args.preset, "cache_state": args.cache_state, "threads": args.threads,
        "scorer_revision": git(scorer, "rev-parse", "HEAD"),
        "harness_revision": git(REPO_ROOT, "rev-parse", "HEAD"),
        "harness_diff_sha256": sha256(git(REPO_ROOT, "diff", "HEAD", "--", "common", "evaluation",
                                         "harness", "knowledge", "splits", "uv.lock").encode()).hexdigest(),
        "harness_flags": harness_flags,
        "tags_sha256": sha256(tags.read_bytes()).hexdigest(),
        "examples_sha256": sha256(json.dumps(pool).encode()).hexdigest(),
    }

    vm_metadata = getattr(args, "vm_metadata", None)
    if vm_metadata:
        params["vm"] = read_json(vm_metadata)
    if max_model_len is not None:
        params["max_model_len"] = max_model_len

    def server_snapshot() -> dict:
        if max_model_len is None:
            return check_server(args.preset)
        return check_server(args.preset, max_model_len)

    def fresh_server() -> None:
        if args.backend == "vllm" and any(vllm_metrics.workload_counters(server_snapshot()).values()):
            raise ValueError("disabled, cold and prime runs require a fresh server with no completed workload")

    argv = [*harness_flags, "--split", split, "--ids", ",".join(ids),
            "--task-model", TASK_MODELS[args.backend], "--threads", str(args.threads),
            "--tags-file", str(tags), "--examples-run", args.examples_run]
    if getattr(args, "server_command_file", None) and (not checkpointed or args.backend != "vllm"):
        raise ValueError("--server-command-file requires a checkpointed vLLM run")
    if checkpointed:
        params["checkpoint_schema"] = 1
        params["runner_diff_sha256"] = runner_diff_sha256()
        command_file = getattr(args, "server_command_file", None)
        if command_file:
            command = command_file.read_bytes()
            params["server_command_sha256"] = sha256(command).hexdigest()
            if A5_FLAG in harness_flags:
                params.update(concurrency_command_signature(command))
        checkpoints.run_checkpointed(run_path(args.name), params, argv, resume=getattr(args, "resume", False), preflight=fresh_server)
        print(f"Scored {args.name}. See the private run report for completion and telemetry coverage.")
        return

    if args.backend == "vllm":
        counters = vllm_metrics.workload_counters(server_snapshot())
        if args.cache_state in {"disabled", "cold", "prime"} and any(counters.values()):
            raise ValueError("base, cold and prime runs require a fresh server with no completed workload")
        if args.cache_state == "warm":
            if not args.primed_by:
                raise ValueError("a warm run requires --primed-by <run name>")
            prime = run_path(args.primed_by)
            prime_meta = read_json(prime / "serving_run.json")
            prime_state = prime_meta.get("cache_state")
            if prime_state not in {"cold", "prime"} or prime_meta != (params | {"cache_state": prime_state}):
                raise ValueError("warm run must match the preceding cold or prime run's configuration")
            prime_rows = [json.loads(line) for line in (prime / "summary.jsonl").read_text(encoding="utf-8").splitlines()]
            if ({row["scenario_id"] for row in prime_rows} != set(ids) or len(prime_rows) != len(ids)
                    or any(not row["calls"] or row.get("error_kind") == "exception" for row in prime_rows)):
                raise ValueError("prime run did not complete model traffic for every question")
            prime_metrics = read_json(prime / "vllm_metrics.json")
            if counters != prime_metrics["workload_after"] or not counters["prefix_queries"]:
                raise ValueError("warm run must follow the prime on the same idle prefix-enabled server")
            params["primed_by"] = args.primed_by
    path = run_path(args.name)
    path.mkdir(mode=0o700, exist_ok=False)
    (path / "serving_run.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    cmd = [sys.executable, "-m", "harness.run", *argv, "--name", args.name]
    with (path / "harness.log").open("w", encoding="utf-8") as log:
        # UTF-8 child output matches the log's encoding on Windows, whose default is a legacy code page.
        env = {**os.environ, "PYTHONUTF8": "1"}
        status = subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    if status.returncode:
        raise SystemExit(f"harness exited {status.returncode}. See the private run log for {args.name}.")
    print(f"Completed {args.name}. Outputs are in its private HARNESS_OUT_DIR folder.")


def hourly_rate(value: str) -> float:
    rate = float(value)
    if not math.isfinite(rate) or rate < 0:
        raise argparse.ArgumentTypeError("VM rate must be finite and nonnegative")
    return rate


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    low = math.floor(index)
    return ordered[low] + (index - low) * (ordered[math.ceil(index)] - ordered[low])


def gpu_peak(path: Path, timing: dict) -> float | None:
    if not path.is_file():
        return None
    samples = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, skipinitialspace=True):
            timestamp = datetime.fromisoformat(row["timestamp"].strip().replace("/", "-"))
            if timestamp.tzinfo is None:
                timestamp = timestamp.replace(tzinfo=UTC)
            if timing["started_at"] <= timestamp.timestamp() <= timing["ended_at"]:
                for key, value in row.items():
                    if key.split()[0] == "memory.used":
                        samples.append(float(value))
    return max(samples, default=None)


def report_row(name: str, hourly: float | None, cost: float | None) -> tuple[dict, dict, dict]:
    path = run_path(name)
    meta = read_json(path / "serving_run.json")
    scored, server, coverage = checkpoints.measurement(path)
    if meta.get("checkpoint_schema") and not coverage:
        raise ValueError(f"{name} is interrupted; resume it before generating a scored report")
    timing = read_json(scored / "batch_timing.json")
    rows = [json.loads(line) for line in (scored / "summary.jsonl").read_text(encoding="utf-8").splitlines()]
    scores = {(r["scenario_id"], r["rep"]): r for r in rows}
    if len(scores) != len(rows) or set(scores) != {(sid, 0) for sid in meta["ids"]}:
        raise ValueError(f"{name} has missing, duplicate or extra questions")
    if meta["backend"] == "vllm" and not coverage:
        server = read_json(path / "vllm_metrics.json")
    if meta["backend"] == "vllm" and not coverage and (server.get("generation_tokens") or 0) <= 0:
        raise ValueError(f"{name} has no generated vLLM tokens")
    if meta["cache_state"] == "prime":
        raise ValueError(f"{name} is a cache-priming run")
    inputs = read_json(path / "input_digests.json")
    if meta["cache_state"] == "warm":
        prime = run_path(meta["primed_by"])
        if (inputs != read_json(prime / "input_digests.json")
                or server["workload_before"] != read_json(prime / "vllm_metrics.json")["workload_after"]):
            raise ValueError(f"{name} has a mismatched cache-priming run")
    n = len(rows)
    seconds = coverage.get("wall_clock_s", timing["seconds"])
    engine_out = coverage.get("engine_out_tokens", server.get("generation_tokens"))
    failures = sum(bool(row.get("error")) for row in rows)
    completed = n - failures
    resumed = coverage.get("resumed", False)

    def per_second(value: float | None) -> float | None:
        return value / seconds if value is not None and seconds else None

    durations = [r["seconds"] for r in rows]
    output_tokens = sum(r["output_tokens"] for r in rows)
    input_tokens = sum(r["input_tokens"] for r in rows)
    calls_per_q = sum(r["calls"] for r in rows) / n if all("calls" in r for r in rows) else None
    contexts = [r["max_observed_context_tokens"] for r in rows if r.get("max_observed_context_tokens") is not None]
    per_call_contexts = [tokens for row in rows for tokens in row.get("per_call_context_tokens", [])]
    round2_decisions = [row["round2_skipped"] for row in rows if isinstance(row.get("round2_skipped"), bool)]
    adaptive_explore = "--adaptive-explore" in meta["harness_flags"]
    round2_skips = sum(round2_decisions) if adaptive_explore else 0
    finish_reasons = Counter()
    phases = Counter()
    compactions = Counter(dict.fromkeys(A5_COMPACTION_REASONS, 0))
    terminal_errors = Counter()
    phase_tokens = Counter()
    terminal_gate_failures = 0
    for row in rows:
        finish_reasons.update(row.get("finish_reasons", {}))
        phases.update({name: fields["seconds"] for name, fields in row.get("phases", {}).items()})
        phase_tokens.update({name: fields.get("output_tokens", 0) for name, fields in row.get("phases", {}).items()})
        observed = row.get("a5_compaction_count", {})
        compactions.update({reason: observed.get(reason, 0) for reason in A5_COMPACTION_REASONS})
        if row.get("error"):
            kind = row.get("error_kind")
            terminal_errors[kind if kind in ("preflight", "aggregation", "exception") else "unclassified"] += 1
            failure = str(row["error"]).lower()
            terminal_gate_failures += kind in ("preflight", "exception") or any(
                phrase in failure for phrase in ("could not be parsed", "syntax error", "context length",
                                                  "context window", "token budget", "transport", "timeout")
            )
    observation_file = path / "server_observation.json"
    observations = read_json(observation_file) if observation_file.is_file() else {}
    observation_counts = {
        key: value if type(value := observations.get(key)) is int and value >= 0 else None
        for key in SERVER_OBSERVATION_FIELDS
    }
    observation_counts["max_num_seqs"] = meta.get("max_num_seqs", observation_counts["max_num_seqs"])
    peak_files = [(path / "gpu.csv", timing)]
    if coverage:
        peak_files = [(path / segment["name"] / "gpu.csv", segment["timing"])
                      for segment in coverage["sessions"] if segment["started_work"] and segment["timing"] is not None]
    peaks = [peak for gpu, bounds in peak_files if (peak := gpu_peak(gpu, bounds)) is not None]

    def metric(name: str, field: str):
        return (server.get(name) or {}).get(field)

    prefill = metric("prefill_s", "mean")
    decode = metric("decode_s", "mean")
    timed_attempts = coverage.get("sessions", [])
    client_timeouts = (
        sum(session["client_timeouts"] for session in timed_attempts)
        if timed_attempts and all("client_timeouts" in session for session in timed_attempts)
        else sum(row["client_timeouts"] for row in rows) if all("client_timeouts" in row for row in rows) else None
    )
    vm = meta.get("vm", {})
    hourly = vm.get("hourly_vm_usd", hourly)
    spot_hourly = vm.get("historical_spot_hourly_usd")
    result = {
        "Run": name, "Preset": meta["preset"], "Cache": meta["cache_state"], "Clients": meta["threads"],
        "track": 2, "timestamp": datetime.fromtimestamp(
            coverage.get("first_observed_start") or timing["started_at"], UTC
        ).isoformat(),
        "git_sha": meta["harness_revision"], "harness_flags": meta["harness_flags"],
        "harness_diff_sha256": meta["harness_diff_sha256"], "runner_diff_sha256": meta.get("runner_diff_sha256"),
        "server_command_sha256": meta.get("server_command_sha256"),
        "server_command_except_max_num_seqs_sha256": meta.get("server_command_except_max_num_seqs_sha256"),
        "max_model_len": meta.get("max_model_len"),
        **observation_counts,
        "hourly_vm_usd": hourly if meta["backend"] == "vllm" else None,
        "provisioning_model": vm.get("provisioning_model"),
        "vm_zone": vm.get("zone"),
        "vm_machine_type": vm.get("machine_type"),
        "historical_spot_hourly_usd": spot_hourly,
        "spot_equivalent_cost_per_q": seconds * spot_hourly / (3600 * completed)
        if spot_hourly is not None and seconds is not None and completed else None,
        "split": "val" if meta["stage"] == "val" else "train",
        "prefix_cache": meta["preset"] not in PREFIX_OFF if meta["backend"] == "vllm" else None,
        "client_token_scope": "latest scored attempt per question",
        "engine_token_scope": "all measured benchmark sessions including retries",
        "mtp_steps": 0 if meta["preset"] in VLLM_PRESETS and meta["preset"] not in MTP_PRESETS else None,
        "N": n, "Errors": failures, "Batch s": seconds, "Question p50 s": quantile(durations, 0.5),
        "Question p90 s": quantile(durations, 0.9), "TTFT p50 s": metric("ttft_s", "p50"),
        "TTFT p90 s": metric("ttft_s", "p90"), "TPOT mean s": metric("tpot_s", "mean"),
        "TPOT p90 s": metric("tpot_s", "p90"), "ITL mean s": metric("itl_s", "mean"),
        "Queue mean s": metric("queue_s", "mean"), "Queue p50 s": metric("queue_s", "p50"),
        "Queue p90 s": metric("queue_s", "p90"), "Prefill mean s": prefill, "Decode mean s": decode,
        "queue_p95_s": metric("queue_s", "p95"), "queue_observations": metric("queue_s", "count"),
        "Input tok/q": input_tokens / n, "Output tok/q": output_tokens / n,
        "Output tok/s": per_second(output_tokens), "Total tok/s": per_second(input_tokens + output_tokens),
        "Server output tok/s": per_second(engine_out),
        "Server requests": server.get("requests"), "Server preemptions": server.get("preemptions"),
        "Attempted questions/min": per_second(n * 60),
        "Questions/min": per_second(completed * 60),
        "GPU peak MiB": max(peaks, default=None), "Prefix hit rate": server.get("prefix_hit_rate"),
        "MTP acceptance": server.get("spec_acceptance"), "Closeness": mean(r["closeness"] for r in rows),
        "Exact": f"{sum(r['strict'] for r in rows)}/{n}",
        "Est. compute USD/q": seconds * hourly / (3600 * completed)
        if hourly is not None and seconds is not None and completed and meta["backend"] == "vllm" else None,
        "Actual USD": cost, "Actual USD/q": cost / completed if cost is not None and completed else None,
        "attempted_questions": n, "completed_questions": completed, "resumed": resumed,
        "completed_no_error": completed, "error_breakdown": dict(terminal_errors),
        "terminal_gate_failures": terminal_gate_failures,
        "terminal_preflight_failures": terminal_errors["preflight"],
        "preflight_error_attempts": sum(len(row.get("preflight_errors", [])) for row in rows),
        "a5_compaction_count": dict(compactions) if A5_FLAG in meta["harness_flags"] else None,
        "flagged": resumed or n != completed,
        "observed_wall_clock_s": coverage.get("observed_wall_clock_s", timing["seconds"]),
        "calls_per_q": calls_per_q, "total_in_tokens": input_tokens, "total_out_tokens": output_tokens,
        "client_out_tokens": output_tokens, "engine_out_tokens": engine_out,
        "output_tokens_per_second": per_second(output_tokens),
        "observed_engine_out_tokens": coverage.get("observed_engine_out_tokens", engine_out),
        "client_timeouts": client_timeouts,
        "client_connection_errors": sum(r["client_connection_errors"] for r in rows)
        if all("client_connection_errors" in r for r in rows) else None,
        "per_call_context_p50_tokens": quantile(per_call_contexts, 0.50) if per_call_contexts else None,
        "per_call_context_p95_tokens": quantile(per_call_contexts, 0.95) if per_call_contexts else None,
        "per_call_context_count": len(per_call_contexts),
        "max_observed_context_tokens": max(contexts, default=None),
        "round2_skip_count": round2_skips if not adaptive_explore or round2_decisions else None,
        "round2_skip_rate": round2_skips / n if not adaptive_explore or len(round2_decisions) == n else None,
        "finish_reasons": dict(finish_reasons) or None, "engine_finish_reasons": server.get("finish_reasons"),
        "predictor_seconds": dict(phases) or None,
        "predictor_output_tokens": dict(phase_tokens) or None,
        **{key: sum(row[key] for row in rows if not row.get("error")) for key in
           ("adapter_parse_failures", "writer_python_parse_failures", "writer_retries")
           if all(type(row.get(key)) is int and row[key] >= 0 for row in rows)},
        "TTFT p95 s": metric("ttft_s", "p95"), "TPOT p50 s": metric("tpot_s", "p50"),
        "TPOT p95 s": metric("tpot_s", "p95"), "MTP mean accepted": server.get("mtp_mean_accept"),
    }
    signature = {k: meta[k] for k in ("stage", "ids", "harness_revision", "harness_diff_sha256",
                                      "harness_flags", "scorer_revision", "tags_sha256", "examples_sha256")}
    flags = meta["harness_flags"]
    signature["decoding"] = {
        flag: flags[flags.index(flag) + 1] for flag in ("--reasoning", "--temperature", "--max-tokens") if flag in flags
    }
    signature["single_attempt_transport"] = "--vllm-single-attempt" in flags
    signature["inputs"] = inputs
    if vm:
        signature["vm"] = vm
        signature["server_command_sha256"] = meta.get("server_command_sha256")
    return result, scores, signature


def wave2c_pair_matches(base: dict, result: dict, original: dict, candidate: dict, *, concurrency: bool) -> bool:
    fixed_result_keys = ("Preset", "Cache", "max_model_len", "runner_diff_sha256")
    if (any(base[key] != result[key] for key in fixed_result_keys)
            or base["resumed"] or result["resumed"] or not original.get("vm")):
        return False
    if not original.get("server_command_sha256") or not candidate.get("server_command_sha256"):
        return False
    if concurrency:
        fingerprint = "server_command_except_max_num_seqs_sha256"
        if (not base.get(fingerprint) or base[fingerprint] != result.get(fingerprint)
                or base["Clients"] == result["Clients"] or A5_FLAG not in original["harness_flags"]
                or any(row["Clients"] != row.get("max_num_seqs") for row in (base, result))):
            return False
        key = "server_command_sha256"
        return {k: v for k, v in original.items() if k != key} == {k: v for k, v in candidate.items() if k != key}
    flags = original["harness_flags"]
    return (base["Clients"] == result["Clients"] and A5_FLAG not in flags
            and original | {"harness_flags": [*flags, A5_FLAG]} == candidate)


def report(args: argparse.Namespace) -> None:
    actual = read_json(args.actual_costs) if args.actual_costs else {}
    baseline, *others = [report_row(name, args.hourly_vm_usd, actual.get(name)) for name in args.names]
    base_result, base_scores, base_signature = baseline
    base_result["Paired Δ Closeness"] = 0.0
    base_result["Paired Δ Exact pp"] = 0.0
    base_result["paired_w_t_l"] = f"0/{len(base_scores)}/0"
    for result, scores, signature in others:
        if getattr(args, "allow_a5_change", False) or getattr(args, "compare_concurrency", False):
            matches = wave2c_pair_matches(base_result, result, base_signature, signature,
                                          concurrency=getattr(args, "compare_concurrency", False))
        elif getattr(args, "allow_harness_change", False):
            harness_fields = {"harness_revision", "harness_diff_sha256", "harness_flags"}
            comparable = {key: value for key, value in signature.items() if key not in harness_fields}
            expected = {key: value for key, value in base_signature.items() if key not in harness_fields}
            matches = comparable == expected
        else:
            matches = signature == base_signature
        if not matches:
            raise ValueError(f"input mismatch against {base_result['Run']}: {result['Run']}")
        deltas = [r["closeness"] - base_scores[k]["closeness"] for k, r in scores.items()]
        result["Paired Δ Closeness"] = mean(deltas)
        wins = sum(delta > 1e-12 for delta in deltas)
        losses = sum(delta < -1e-12 for delta in deltas)
        result["paired_w_t_l"] = f"{wins}/{len(deltas) - wins - losses}/{losses}"
        result["Paired Δ Exact pp"] = 100 * mean(int(r["strict"]) - int(base_scores[k]["strict"]) for k, r in scores.items())
    results = [base_result, *(result for result, _, _ in others)]
    if getattr(args, "json", False):
        print(json.dumps(results, indent=2))
        return
    columns = list(base_result)
    writer = csv.DictWriter(sys.stdout, fieldnames=columns, lineterminator="\n")  # no \r\r\n on Windows
    writer.writeheader()
    writer.writerows(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    endpoint = commands.add_parser("check-endpoint")
    endpoint.add_argument("--preset", choices=VLLM_PRESETS, default="base")
    runner = commands.add_parser("run")
    runner.add_argument("--stage", choices=["smoke", "train", "train-full", "val", "profile"], required=True)
    runner.add_argument("--train-ids", help="comma-separated Train IDs for --stage train")
    runner.add_argument("--max-model-len", type=int, help="expected vLLM context length (default: 65536)")
    runner.add_argument("--backend", choices=TASK_MODELS, required=True)
    runner.add_argument("--preset", choices=("api", *VLLM_PRESETS), required=True)
    runner.add_argument("--cache-state", choices=["provider", "disabled", "cold", "prime", "warm"], required=True)
    runner.add_argument("--threads", type=int, choices=[1, 2, 4, 5, 6, 8], required=True)
    runner.add_argument("--vllm-single-attempt", action="store_true", help="enable one-attempt vLLM transport")
    runner.add_argument("--a3-context-cap", action="store_true", help="enable A3 output cap with 32K headroom")
    runner.add_argument(A5_FLAG, action="store_true", help="enable phase caps and findings compaction with A3")
    runner.add_argument(A6_FLAG, action="store_true", help="request a brief writer schema-mapping plan")
    runner.add_argument("--max-tokens", type=int,
                        help="uniform output cap for every request (default 32000); control arm for A3")
    runner.add_argument("--vm-metadata", type=Path, help="verified provisioning tier, zone and USD/hour")
    runner.add_argument("--adaptive-explore", action="store_true", help="enable A1 evidence-triggered exploration")
    runner.add_argument("--primed-by", help="name of the matching cold or cache-priming run")
    runner.add_argument("--tags-file", type=Path, required=True)
    runner.add_argument("--examples-run", required=True)
    runner.add_argument("--name", required=True)
    mode = runner.add_mutually_exclusive_group()
    mode.add_argument("--checkpoint", action="store_true", help="save per-question records under the private run directory")
    mode.add_argument("--resume", action="store_true", help="resume the same checkpointed run")
    runner.add_argument("--server-command-file", type=Path, help="fingerprint the saved vLLM launch command")
    recovery = commands.add_parser("recover-metrics", help="close a session with a saved idle VM loopback scrape")
    recovery.add_argument("name", help="checkpointed run name")
    recovery.add_argument("session", help="session directory name")
    recovery.add_argument("scrape", type=Path, help="raw Prometheus /metrics from the original engine")
    summary = commands.add_parser("report", help="write a paired CSV with the first run as reference")
    summary.add_argument("names", nargs="+")
    summary.add_argument("--hourly-vm-usd", type=hourly_rate)
    summary.add_argument("--json", action="store_true", help="emit a JSON artifact for the experiment ledger")
    comparison = summary.add_mutually_exclusive_group()
    comparison.add_argument("--allow-harness-change", action="store_true",
                            help="compare harness levers while enforcing identical scoring and data inputs")
    comparison.add_argument("--allow-a5-change", action="store_true",
                            help="allow only A5 added to the baseline harness flags")
    comparison.add_argument("--compare-concurrency", action="store_true",
                            help="compare paired A5 runs with only matched client/server concurrency changed")
    summary.add_argument("--actual-costs", type=Path, help="JSON mapping run name to attributed USD billed")
    args = parser.parse_args()
    if args.command == "run":
        os.umask(0o077)
        run(args)
    elif args.command == "check-endpoint":
        smoke_endpoint(args.preset)
    elif args.command == "recover-metrics":
        os.umask(0o077)
        checkpoints.recover_metrics(run_path(args.name), args.session, args.scrape)
    else:
        report(args)


if __name__ == "__main__":
    main()
