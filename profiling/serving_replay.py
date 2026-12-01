"""Replay the first real request per frozen training question at a fixed length."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch
from urllib.request import ProxyHandler, Request, build_opener

import dspy

from common.adapter import StaticFirstAdapter
from common.lm import MeteredLM, make_lm
from evaluation.scenario import load_scenario
from harness import run as harness
from harness.records import load_records
from profiling import serving_bench, vllm_metrics


class FirstRequestCaptured(BaseException):
    """Exit the offline capture before DSPy can retry or request a fallback."""


def collect_requests(tags_file: Path, examples_run: str, tokens: int, id_spec: str | None = None) -> list[dict]:
    ids = serving_bench.train_ids(id_spec)
    argv = ["harness.run", *serving_bench.HARNESS_FLAGS, "--split", "train",
            "--ids", ",".join(ids), "--task-model", serving_bench.TASK_MODELS["vllm"],
            "--tags-file", str(tags_file), "--examples-run", examples_run, "--name", "capture-only"]
    with patch.object(sys, "argv", argv):
        args = harness._args()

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


def replay(requests: list[dict], tokens: int, preset: str = "fp8-mtp", clients: int = 4) -> dict:
    before = serving_bench.check_server(preset)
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
        return {"seconds": perf_counter() - start, "prompt_tokens": usage["prompt_tokens"]}

    with ThreadPoolExecutor(max_workers=clients) as pool:
        start = perf_counter()
        rows = list(pool.map(submit, requests))
        seconds = perf_counter() - start
    meters = vllm_metrics.diff(before, serving_bench.check_server(preset))
    expected_tokens = tokens * len(rows)
    if meters["generation_tokens"] != expected_tokens or meters["requests"] != len(rows):
        raise ValueError("Server counters disagree with the fixed replay workload")
    if "mtp" in preset and (meters["spec_draft"] or 0) <= 0:
        raise ValueError(f"Expected MTP draft traffic from the {preset} preset")
    payload_hash = sha256(json.dumps(requests).encode()).hexdigest()
    return {"request_sha256": payload_hash, "preset": preset, "requests": len(rows), "clients": clients,
            "tokens_per_request": tokens, "batch_seconds": seconds,
            "output_tokens_per_second": expected_tokens / seconds,
            "request_p50_seconds": serving_bench.quantile([row["seconds"] for row in rows], 0.5),
            "request_p90_seconds": serving_bench.quantile([row["seconds"] for row in rows], 0.9),
            "rows": rows, "vllm": meters}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tags-file", type=Path, required=True)
    parser.add_argument("--examples-run", required=True)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--prepare-only", action="store_true", help="Check the workload offline")
    parser.add_argument("--ids", help="comma-separated training IDs (default: the frozen pilot list)")
    parser.add_argument("--preset", choices=serving_bench.VLLM_PRESETS, default="fp8-mtp",
                        help="the preset the server is running (checked against /metrics)")
    parser.add_argument("--clients", type=int, choices=[1, 2, 4, 8], default=4)
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    requests = collect_requests(args.tags_file, args.examples_run, args.tokens, args.ids)
    result = ({"requests": len(requests), "tokens_per_request": args.tokens} if args.prepare_only
              else replay(requests, args.tokens, args.preset, args.clients))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
