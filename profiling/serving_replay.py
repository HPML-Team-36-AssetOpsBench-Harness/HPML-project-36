"""Replay the first real request per frozen training question at a fixed length."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from datetime import UTC, datetime
import json
import os
from pathlib import Path
from threading import Event, Thread
from time import perf_counter, time
from unittest.mock import patch
from urllib.request import ProxyHandler, Request, build_opener

import dspy

from common.adapter import StaticFirstAdapter
from common.lm import MeteredLM, make_lm
from common.paths import REPO_ROOT
from evaluation.scenario import load_scenario, load_split
from harness import run as harness
from harness.records import load_records
from profiling import serving_bench, vllm_metrics


class FirstRequestCaptured(BaseException):
    """Exit the offline capture before DSPy can retry or request a fallback."""


def request_digest(requests: list[dict]) -> str:
    return sha256(json.dumps(requests).encode()).hexdigest()


def collect_requests(tags_file: Path, examples_run: str, tokens: int, ids: list[str] | None = None) -> list[dict]:
    if ids is None:
        ids = [str(sid) for sid in serving_bench.read_json(REPO_ROOT / "splits/splits.json")["forced_train"]]
    if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(load_split("train")):
        raise ValueError("replay IDs must be unique Train questions")
    argv = [*serving_bench.HARNESS_FLAGS, "--split", "train",
            "--ids", ",".join(ids), "--task-model", serving_bench.TASK_MODELS["vllm"],
            "--tags-file", str(tags_file), "--examples-run", examples_run, "--name", "capture-only"]
    args = harness._args(argv)

    requests = []

    def capture(lm, prompt=None, messages=None, **kwargs):
        if not messages or prompt is not None:
            raise ValueError("Expected a chat request from the frozen harness")
        sampling = lm.kwargs | kwargs
        requests.append({
            "model": lm.model.removeprefix("openai/"), "messages": messages,
            "temperature": sampling["temperature"], **sampling["extra_body"],
            "min_tokens": tokens, "max_tokens": tokens, "ignore_eos": True,
        })
        raise FirstRequestCaptured

    def cache_miss(sid: str):
        raise RuntimeError(f"Missing cached records for training question {sid}")

    with (
        patch.dict(os.environ, LM_REASONING=args.reasoning),
        patch.object(MeteredLM, "forward", capture),
        patch("harness.label_once.load_records", side_effect=lambda sid: load_records(sid, fetch=cache_miss)),
    ):
        for sid in ids:
            lm = make_lm(args.task_model, temperature=args.temperature, max_tokens=args.max_tokens)
            try:
                with dspy.context(lm=lm, adapter=StaticFirstAdapter()):
                    harness.make_program(args)(scenario_id=sid, question=load_scenario(sid).question)
            except FirstRequestCaptured:
                continue
            raise RuntimeError(f"Training question {sid} sent no chat request")
    return requests


def replay(
    requests: list[dict],
    tokens: int,
    *,
    preset: str = "base",
    concurrency: int = 1,
    max_model_len: int = 65536,
    gpu_log: Path | None = None,
    hourly_vm_usd: float | None = None,
    mtp_steps: int | None = None,
    cuda_graphs: str = "off",
    server_command_sha256: str | None = None,
    sample_kv: bool = False,
) -> dict:
    before = serving_bench.check_server(preset, max_model_len)
    if any(vllm_metrics.workload_counters(before).values()):
        raise ValueError("Start the replay with a fresh server and empty prefix cache")
    url = before["url"] + "/v1/chat/completions"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.getenv('VLLM_API_KEY', 'EMPTY')}"}

    def submit(payload: dict) -> dict:
        start = perf_counter()
        opener = build_opener(ProxyHandler({}))
        with opener.open(Request(url, json.dumps(payload).encode(), headers), timeout=180) as response:
            result = json.load(response)
        usage = result["usage"]
        if usage["completion_tokens"] != tokens or result["choices"][0]["finish_reason"] != "length":
            raise ValueError("Replay request did not finish at the fixed output length")
        return {"seconds": perf_counter() - start, "prompt_tokens": usage["prompt_tokens"],
                "output_tokens": usage["completion_tokens"], "finish_reason": "length"}

    finished = Event()
    kv_samples = []

    def sample() -> None:
        while not finished.is_set():
            try:
                metrics = vllm_metrics.parse(vllm_metrics._get(before["url"] + "/metrics", timeout=2))
                usage = vllm_metrics._total(metrics, vllm_metrics.GAUGES["kv_cache_usage"])
                if usage is not None:
                    kv_samples.append(usage)
            except OSError:
                pass
            finished.wait(0.5)

    sampler = Thread(target=sample) if sample_kv else None
    if sampler is not None:
        sampler.start()
    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            began_at = time()
            start = perf_counter()
            rows = list(pool.map(submit, requests))
            seconds = perf_counter() - start
            ended_at = time()
    finally:
        finished.set()
        if sampler is not None:
            sampler.join()
    meters = vllm_metrics.diff(before, serving_bench.check_server(preset, max_model_len))
    expected_tokens = tokens * len(rows)
    if meters["generation_tokens"] != expected_tokens or meters["requests"] != len(rows):
        raise ValueError("Server counters disagree with the fixed replay workload")
    if (preset in serving_bench.MTP_PRESETS) != bool((meters["spec_draft"] or 0) > 0):
        raise ValueError("MTP draft traffic disagrees with the selected replay preset")
    peak_mib = serving_bench.gpu_peak(gpu_log, {"started_at": began_at, "ended_at": ended_at}) if gpu_log else None
    compute = seconds * hourly_vm_usd / 3600 if hourly_vm_usd is not None else None
    payload_hash = request_digest(requests)
    return {"track": 1, "timestamp": datetime.fromtimestamp(began_at, UTC).isoformat(),
            "git_sha": serving_bench.git(REPO_ROOT, "rev-parse", "HEAD"),
            "runner_diff_sha256": serving_bench.runner_diff_sha256(), "serving_preset": preset,
            "concurrency": concurrency, "prefix_cache": preset not in serving_bench.PREFIX_OFF,
            "mtp_steps": mtp_steps, "max_model_len": max_model_len, "cuda_graphs": cuda_graphs,
            "server_command_sha256": server_command_sha256, "split": "train",
            "request_sha256": payload_hash, "requests": len(rows), "clients": concurrency,
            "tokens_per_request": tokens, "batch_seconds": seconds,
            "output_tokens_per_second": expected_tokens / seconds,
            "request_p50_seconds": serving_bench.quantile([row["seconds"] for row in rows], 0.5),
            "request_p90_seconds": serving_bench.quantile([row["seconds"] for row in rows], 0.9),
            "client_out_tokens": expected_tokens, "engine_out_tokens": meters["generation_tokens"],
            "max_observed_context_tokens": max(row["prompt_tokens"] + row["output_tokens"] for row in rows),
            "peak_vram_gb": peak_mib / 1024 if peak_mib is not None else None,
            "sampled_peak_kv_usage": max(kv_samples, default=None), "kv_occupancy_samples": len(kv_samples),
            "hourly_vm_usd": hourly_vm_usd,
            "est_cost_per_1k_out_tokens": compute * 1000 / expected_tokens if compute is not None else None,
            "rows": rows, "vllm": meters}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tags-file", type=Path, required=True)
    parser.add_argument("--examples-run", required=True)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--train-ids", help="comma-separated Train IDs, in replay order")
    parser.add_argument("--preset", choices=serving_bench.VLLM_PRESETS, default="base")
    parser.add_argument("--concurrency", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--copies", type=int, choices=(1, 2, 3), default=1,
                        help="repeat the ordered Train request bodies without editing them")
    parser.add_argument("--expected-request-sha256", help="require this digest before sending requests")
    parser.add_argument("--max-model-len", type=int, default=65536)
    parser.add_argument("--mtp-steps", type=int, choices=(1, 2, 3), help="declared draft width in the VM launch")
    parser.add_argument("--cuda-graphs", choices=("off", "default"), default="off", help="declared VM graph setting")
    parser.add_argument("--server-command-file", type=Path, help="fingerprint the saved vLLM launch command")
    parser.add_argument("--gpu-log", type=Path, help="local copy of the matching VM GPU sampler CSV")
    parser.add_argument("--sample-kv", action="store_true", help="sample live KV occupancy twice per second")
    parser.add_argument("--hourly-vm-usd", type=serving_bench.hourly_rate)
    parser.add_argument("--prepare-only", action="store_true", help="Check the workload offline")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if args.max_model_len <= args.tokens:
        parser.error("--max-model-len must leave room for the prompt")
    mtp = args.preset in serving_bench.MTP_PRESETS
    if args.mtp_steps and not mtp:
        parser.error("--mtp-steps requires an MTP preset")
    ids = args.train_ids.split(",") if args.train_ids else None
    requests = collect_requests(args.tags_file, args.examples_run, args.tokens, ids) * args.copies
    digest = request_digest(requests)
    if args.expected_request_sha256 and args.expected_request_sha256 != digest:
        parser.error("captured workload differs from the expected request digest")
    if not args.prepare_only and args.concurrency > max(4, len(requests)):
        parser.error("concurrency exceeds the number of captured requests")
    if args.prepare_only:
        result = {"requests": len(requests), "tokens_per_request": args.tokens,
                  "request_sha256": digest}
    else:
        result = replay(requests, args.tokens, preset=args.preset, concurrency=args.concurrency,
                        max_model_len=args.max_model_len, gpu_log=args.gpu_log, hourly_vm_usd=args.hourly_vm_usd,
                        mtp_steps=args.mtp_steps if mtp else 0, cuda_graphs=args.cuda_graphs,
                        server_command_sha256=sha256(args.server_command_file.read_bytes()).hexdigest()
                        if args.server_command_file else None, sample_kv=args.sample_kv)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
