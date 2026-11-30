"""Run and compare the fixed AssetOpsBench serving workload."""

from __future__ import annotations

import argparse
import csv
from datetime import UTC, datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from common.paths import REPO_ROOT, assetopsbench_dir, out_dir
from profiling import vllm_metrics

TASK_MODELS = {"api": "tokenrouter/qwen/qwen3.5-9b", "vllm": "vllm/qwen3.5-9b"}
VLLM_PRESETS = ("base", "prefix", "fp8", "mtp", "fp8-mtp", "mtp-fp8-kv")
HARNESS_FLAGS = (
    "--program", "label_once", "--explore-rounds", "2", "--review-rounds", "0",
    "--repeats", "1", "--scheme-examples", "--tag-check", "--robust-code",
    "--worked-examples", "3", "--exact-samples", "--literal-check", "--helpers",
    "--temperature", "0", "--reasoning", "off", "--max-tokens", "32000",
    "--record-input-digests",
)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_train_ids(explicit: str | None = None) -> list[str]:
    from evaluation.scenario import load_split

    if explicit is None:
        return [str(sid) for sid in read_json(REPO_ROOT / "splits/splits.json")["forced_train"]]
    ids = [sid.strip() for sid in explicit.split(",")]
    if len(ids) != len(set(ids)) or not set(ids).issubset(load_split("train")):
        raise ValueError("--train-ids requires distinct IDs from the training split")
    return ids


def run_path(name: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
        raise ValueError("run name must be a single filename")
    path = out_dir() / name
    if path.is_symlink():
        raise ValueError("run directory must not be a symlink")
    return path


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def check_server(preset: str) -> dict:
    endpoint = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
    url = urlsplit(endpoint)
    if (url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or url.path != "/v1" or url.query or url.fragment or url.username is not None):
        raise ValueError("VLLM_BASE_URL must be the local HTTP tunnel endpoint ending in /v1")
    snapshot = vllm_metrics.snapshot(endpoint.removesuffix("/v1"))
    if str(snapshot.get("version")).split("+")[0] != "0.22.0":
        raise ValueError("expected vLLM 0.22.0")
    if not any(model["id"] == "qwen3.5-9b" and model["max_model_len"] == 65536
               for model in snapshot.get("models", [])):
        raise ValueError("expected qwen3.5-9b with max_model_len 65536")
    cache = snapshot.get("cache_config") or {}
    enabled = cache.get("enable_prefix_caching")
    if enabled is not None and enabled.lower() != str(preset != "base").lower():
        raise ValueError("server prefix-cache setting does not match the preset")
    if preset == "mtp-fp8-kv" and cache.get("cache_dtype") not in {"fp8", "fp8_e4m3"}:
        raise ValueError("expected FP8 attention KV cache for mtp-fp8-kv")
    return snapshot


def smoke_endpoint(preset: str, thinking_on: bool = False) -> None:
    before = check_server(preset)
    payload = {
        "model": "qwen3.5-9b", "messages": [{"role": "user", "content": "Reply with the word READY."}],
        "temperature": 0, "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False},
    }
    if thinking_on:
        payload["messages"][0]["content"] = "What is 17 times 19? Give the final number."
        payload.update(temperature=1, max_tokens=512)
        del payload["chat_template_kwargs"]
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.getenv('VLLM_API_KEY', 'EMPTY')}"}
    request = Request(before["url"] + "/v1/chat/completions", json.dumps(payload).encode(), headers)
    with urlopen(request, timeout=90) as response:
        result = json.load(response)
    message = result["choices"][0]["message"]
    if not message.get("content") or not result["usage"]["completion_tokens"]:
        raise ValueError("smoke response contains no generated answer")
    if thinking_on and not (message.get("reasoning") or message.get("reasoning_content")):
        raise ValueError("thinking-on smoke response contains no reasoning")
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
        args.cache_state not in (("disabled",) if args.preset == "base" else ("cold", "warm", "prime"))
    ):
        raise ValueError("cache label does not match the selected vLLM preset")
    split = "val" if args.stage == "val" else "train"
    train_ids = getattr(args, "train_ids", None)
    thinking_on = getattr(args, "thinking_on", False)
    if train_ids is not None and args.stage != "train":
        raise ValueError("--train-ids requires --stage train")
    harness_flags = list(HARNESS_FLAGS)
    if thinking_on:
        if args.stage != "train" or args.backend != "vllm":
            raise ValueError("--thinking-on requires a vLLM training run")
        harness_flags[harness_flags.index("--temperature") + 1] = "1"
        harness_flags[harness_flags.index("--reasoning") + 1] = "default"
    if args.stage == "smoke":
        ids = ["51", "10"]
    elif args.stage == "profile":
        ids = ["51"]
    elif args.stage == "train":
        ids = frozen_train_ids(train_ids)
    else:
        ids = load_split("val")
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
    if args.backend == "vllm":
        counters = vllm_metrics.workload_counters(check_server(args.preset))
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
    cmd = [sys.executable, "-m", "harness.run", *harness_flags, "--split", split, "--ids", ",".join(ids),
           "--task-model", TASK_MODELS[args.backend], "--threads", str(args.threads), "--tags-file", str(tags),
           "--examples-run", args.examples_run, "--name", args.name]
    env = os.environ | {"LM_REASONING": "default"} if thinking_on else None
    with (path / "harness.log").open("w", encoding="utf-8") as log:
        status = subprocess.run(cmd, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT, check=False, env=env)
    if status.returncode:
        raise SystemExit(f"harness exited {status.returncode}. See the private run log for {args.name}.")
    print(f"Completed {args.name}. Outputs are in its private HARNESS_OUT_DIR folder.")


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
    timing = read_json(path / "batch_timing.json")
    rows = [json.loads(line) for line in (path / "summary.jsonl").read_text(encoding="utf-8").splitlines()]
    scores = {(r["scenario_id"], r["rep"]): r for r in rows}
    if len(scores) != len(rows) or set(scores) != {(sid, 0) for sid in meta["ids"]}:
        raise ValueError(f"{name} has missing, duplicate or extra questions")
    server = read_json(path / "vllm_metrics.json") if meta["backend"] == "vllm" else {}
    if meta["backend"] == "vllm" and (server.get("generation_tokens") or 0) <= 0:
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
    seconds = timing["seconds"]
    durations = [r["seconds"] for r in rows]
    output_tokens = sum(r["output_tokens"] for r in rows)
    input_tokens = sum(r["input_tokens"] for r in rows)
    failures = sum(bool(r.get("error")) for r in rows)

    def metric(name: str, field: str):
        return (server.get(name) or {}).get(field)

    prefill = metric("prefill_s", "mean")
    decode = metric("decode_s", "mean")
    result = {
        "Run": name, "Preset": meta["preset"], "Cache": meta["cache_state"], "Clients": meta["threads"],
        "N": n, "Errors": failures, "Batch s": seconds, "Question p50 s": quantile(durations, 0.5),
        "Question p90 s": quantile(durations, 0.9), "TTFT p50 s": metric("ttft_s", "p50"),
        "TTFT p90 s": metric("ttft_s", "p90"), "TPOT mean s": metric("tpot_s", "mean"),
        "TPOT p90 s": metric("tpot_s", "p90"), "ITL mean s": metric("itl_s", "mean"),
        "Queue mean s": metric("queue_s", "mean"), "Queue p50 s": metric("queue_s", "p50"),
        "Queue p90 s": metric("queue_s", "p90"), "Prefill mean s": prefill, "Decode mean s": decode,
        "Input tok/q": input_tokens / n, "Output tok/q": output_tokens / n,
        "Output tok/s": output_tokens / seconds, "Total tok/s": (input_tokens + output_tokens) / seconds,
        "Server output tok/s": server["generation_tokens"] / seconds if server else None,
        "Server requests": server.get("requests"), "Server preemptions": server.get("preemptions"),
        "Server length-limited requests": server.get("length_requests"),
        "Attempted questions/min": n * 60 / seconds,
        "Questions/min": (n - failures) * 60 / seconds,
        "GPU peak MiB": gpu_peak(path / "gpu.csv", timing), "Prefix hit rate": server.get("prefix_hit_rate"),
        "MTP acceptance": server.get("spec_acceptance"), "Closeness": mean(r["closeness"] for r in rows),
        "Exact": f"{sum(r['strict'] for r in rows)}/{n}",
        "Est. compute USD/q": seconds * hourly / (3600 * n) if hourly is not None and server else None,
        "Actual USD": cost, "Actual USD/q": cost / n if cost is not None else None,
    }
    signature = {k: meta[k] for k in ("stage", "ids", "harness_revision", "harness_diff_sha256",
                                      "harness_flags", "scorer_revision", "tags_sha256", "examples_sha256")}
    signature["inputs"] = inputs
    return result, scores, signature


def report(args: argparse.Namespace) -> None:
    actual = read_json(args.actual_costs) if args.actual_costs else {}
    baseline, *others = [report_row(name, args.hourly_vm_usd, actual.get(name)) for name in args.names]
    base_result, base_scores, base_signature = baseline
    base_result["Paired Δ Closeness"] = 0.0
    base_result["Paired Δ Exact pp"] = 0.0
    for result, scores, signature in others:
        if signature != base_signature:
            raise ValueError(f"input mismatch against {base_result['Run']}: {result['Run']}")
        result["Paired Δ Closeness"] = mean(r["closeness"] - base_scores[k]["closeness"] for k, r in scores.items())
        result["Paired Δ Exact pp"] = 100 * mean(int(r["strict"]) - int(base_scores[k]["strict"]) for k, r in scores.items())
    columns = list(base_result)
    writer = csv.DictWriter(sys.stdout, fieldnames=columns)
    writer.writeheader()
    for result, _, _ in [baseline, *others]:
        writer.writerow(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    endpoint = commands.add_parser("check-endpoint")
    endpoint.add_argument("--preset", choices=VLLM_PRESETS, default="base")
    endpoint.add_argument("--thinking-on", action="store_true")
    runner = commands.add_parser("run")
    runner.add_argument("--stage", choices=["smoke", "train", "val", "profile"], required=True)
    runner.add_argument("--backend", choices=TASK_MODELS, required=True)
    runner.add_argument("--preset", choices=("api", *VLLM_PRESETS), required=True)
    runner.add_argument("--cache-state", choices=["provider", "disabled", "cold", "prime", "warm"], required=True)
    runner.add_argument("--threads", type=int, choices=[1, 2, 4], required=True)
    runner.add_argument("--train-ids", help="comma-separated frozen training IDs, in run order")
    runner.add_argument("--thinking-on", action="store_true", help="use template-default reasoning at temperature 1")
    runner.add_argument("--primed-by", help="name of the matching cold or cache-priming run")
    runner.add_argument("--tags-file", type=Path, required=True)
    runner.add_argument("--examples-run", required=True)
    runner.add_argument("--name", required=True)
    summary = commands.add_parser("report", help="write a paired CSV with the first run as reference")
    summary.add_argument("names", nargs="+")
    summary.add_argument("--hourly-vm-usd", type=float)
    summary.add_argument("--actual-costs", type=Path, help="JSON mapping run name to attributed USD billed")
    args = parser.parse_args()
    if args.command == "run":
        os.umask(0o077)
        run(args)
    elif args.command == "check-endpoint":
        smoke_endpoint(args.preset, args.thinking_on)
    else:
        report(args)


if __name__ == "__main__":
    main()
