"""Server-side metrics of a run against our own vLLM server.

vLLM's /metrics endpoint (Prometheus text) holds counters and histograms since the server
started. We read it before and after a run; the difference is what the run cost on the GPU
side: tokens, prefix-cache hits, time to first token (TTFT), time per output token (TPOT),
end-to-end latency, and the speculative-decoding acceptance rate when MTP is on.

    uv run python -m profiling.vllm_metrics snapshot before.json
    ... run ...
    uv run python -m profiling.vllm_metrics snapshot after.json
    uv run python -m profiling.vllm_metrics diff before.json after.json

harness/run.py does this by itself when the task model is `vllm/...` and writes
`vllm_metrics.json` into the run folder.

Metric names have moved between vLLM versions (e.g. TPOT became inter-token latency), so each
derived number tries a list of names and sums over all label sets.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
import urllib.request

_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)")
_LE = re.compile(r'le="([^"]+)"')
_FINISH_REASON = re.compile(r'(?:\{|,)finished_reason="([^"]+)"[,}]')
_POSITION = re.compile(r'(?:\{|,)position="(\d+)"[,}]')

NAMES = {
    "prompt_tokens": ["vllm:prompt_tokens_total"],
    "generation_tokens": ["vllm:generation_tokens_total"],
    "requests": ["vllm:request_success_total"],
    "prefix_queries": ["vllm:prefix_cache_queries_total", "vllm:gpu_prefix_cache_queries_total"],
    "prefix_hits": ["vllm:prefix_cache_hits_total", "vllm:gpu_prefix_cache_hits_total"],
    "spec_draft": ["vllm:spec_decode_num_draft_tokens_total"],
    "spec_rounds": ["vllm:spec_decode_num_drafts_total"],
    "spec_accepted": ["vllm:spec_decode_num_accepted_tokens_total"],
    "preemptions": ["vllm:num_preemptions_total"],
}
HISTOGRAMS = {
    "ttft_s": ["vllm:time_to_first_token_seconds"],
    "tpot_s": ["vllm:request_time_per_output_token_seconds", "vllm:time_per_output_token_seconds"],
    "itl_s": ["vllm:inter_token_latency_seconds"],
    "e2e_s": ["vllm:e2e_request_latency_seconds"],
    "queue_s": ["vllm:request_queue_time_seconds"],
    "prefill_s": ["vllm:request_prefill_time_seconds"],
    "decode_s": ["vllm:request_decode_time_seconds"],
}
GAUGES = {  # instantaneous; only the "after" snapshot is meaningful
    "kv_cache_usage": ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"],
}


def base_url() -> str:
    """Server root, e.g. http://localhost:8000 (VLLM_BASE_URL may end in /v1)."""
    url = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1").rstrip("/")
    return url.removesuffix("/v1")


def parse(text: str) -> dict[str, float]:
    """Prometheus text -> {'name{labels}': value}."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _LINE.match(line)
        if m:
            try:
                out[m.group(1) + (m.group(2) or "")] = float(m.group(3))
            except ValueError:
                pass
    return out


def _get(url: str, timeout: float = 10) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 - our own server
        return r.read().decode("utf-8")


def snapshot(url: str | None = None) -> dict:
    """Raw metrics plus server facts (vLLM version, model, max length) at this moment."""
    url = url or base_url()
    snap: dict = {"time": time.time(), "url": url, "metrics": parse(_get(f"{url}/metrics"))}
    try:
        snap["version"] = json.loads(_get(f"{url}/version")).get("version")
    except Exception:  # noqa: BLE001 - optional
        pass
    try:
        models = json.loads(_get(f"{url}/v1/models"))["data"]
        snap["models"] = [{"id": m.get("id"), "root": m.get("root"), "max_model_len": m.get("max_model_len")}
                          for m in models]
    except Exception:  # noqa: BLE001 - optional
        pass
    # vLLM exports its cache config as the labels of an info gauge (prefix caching on/off, cache dtype, ...).
    info = [k for k in snap["metrics"] if k.startswith("vllm:cache_config_info{")]
    if info:
        snap["cache_config"] = dict(re.findall(r'(\w+)="([^"]*)"', info[0]))
    return snap


def _series(metrics: dict[str, float], name: str) -> dict[str, float]:
    return {k: v for k, v in metrics.items() if k == name or k.startswith(name + "{")}


def _total(metrics: dict[str, float], names: list[str]) -> float | None:
    for name in names:
        s = _series(metrics, name)
        if s:
            return sum(s.values())
    return None


def _delta(before: dict, after: dict, names: list[str]) -> float | None:
    a = _total(after, names)
    if a is None:
        return None
    return a - (_total(before, names) or 0.0)


def workload_counters(snap: dict) -> dict[str, float | None]:
    return {key: _total(snap["metrics"], NAMES[key]) for key in ("generation_tokens", "prefix_queries", "requests")}


def _spec_accepted_by_position(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    counts: dict[str, float] = {}
    for labels, count in _series(after, "vllm:spec_decode_num_accepted_tokens_per_pos_total").items():
        if match := _POSITION.search(labels):
            position = match.group(1)
            counts[position] = counts.get(position, 0.0) + count - before.get(labels, 0.0)
    return counts


def _buckets(metrics: dict[str, float], name: str) -> dict[float, float]:
    """Cumulative bucket counts by upper bound, summed over label sets."""
    out: dict[float, float] = {}
    for k, v in _series(metrics, name + "_bucket").items():
        m = _LE.search(k)
        if m:
            le = math.inf if m.group(1) in ("+Inf", "inf") else float(m.group(1))
            out[le] = out.get(le, 0.0) + v
    return out


def _quantile(cum: dict[float, float], q: float) -> float | None:
    """Quantile from cumulative histogram buckets, linear inside the bucket (as Prometheus does)."""
    if not cum:
        return None
    bounds = sorted(cum)
    total = cum[bounds[-1]]
    if total <= 0:
        return None
    rank, prev_b, prev_c = q * total, 0.0, 0.0
    for b in bounds:
        c = cum[b]
        if c >= rank:
            if math.isinf(b):
                return prev_b
            return prev_b + (b - prev_b) * ((rank - prev_c) / (c - prev_c) if c > prev_c else 0.0)
        prev_b, prev_c = b, c
    return prev_b


def _hist(before: dict, after: dict, names: list[str]) -> dict | None:
    for name in names:
        if not _series(after, name + "_count"):
            continue
        count = _delta(before, after, [name + "_count"]) or 0.0
        total = _delta(before, after, [name + "_sum"]) or 0.0
        b, a = _buckets(before, name), _buckets(after, name)
        diff = {le: a[le] - b.get(le, 0.0) for le in a}
        return {"count": count, "mean": total / count if count else None,
                "p50": _quantile(diff, 0.5), "p90": _quantile(diff, 0.9),
                "p95": _quantile(diff, 0.95), "p99": _quantile(diff, 0.99)}
    return None


class CounterReset(ValueError):
    """A process restart or regressing counter invalidates the measurement."""


def diff(before: dict, after: dict) -> dict:
    """What happened on the server between two snapshots."""
    mb, ma = before["metrics"], after["metrics"]
    out: dict = {"seconds": round(after["time"] - before["time"], 1),
                 "version": after.get("version"), "models": after.get("models"),
                 "cache_config": after.get("cache_config"),
                 "workload_before": workload_counters(before),
                 "workload_after": workload_counters(after)}
    for key, names in NAMES.items():
        out[key] = _delta(mb, ma, names)
    start_before, start_after = mb.get("process_start_time_seconds"), ma.get("process_start_time_seconds")
    if (start_before is not None and start_after is not None and start_before != start_after
            or any(out[key] is not None and out[key] < 0 for key in NAMES)):
        raise CounterReset("vLLM counters reset during the measurement")
    finish_reasons = {}
    for labels, count in _series(ma, NAMES["requests"][0]).items():
        if match := _FINISH_REASON.search(labels):
            reason = match.group(1)
            finish_reasons[reason] = finish_reasons.get(reason, 0) + count - mb.get(labels, 0)
    if finish_reasons:
        out["finish_reasons"] = finish_reasons
    for key, names in HISTOGRAMS.items():
        out[key] = _hist(mb, ma, names)
    for key, names in GAUGES.items():
        out[key] = _total(ma, names)
    if out["prefix_queries"]:
        out["prefix_hit_rate"] = (out["prefix_hits"] or 0.0) / out["prefix_queries"]
    if out["spec_draft"]:
        out["spec_acceptance"] = (out["spec_accepted"] or 0.0) / out["spec_draft"]
    if out["spec_rounds"] and out["spec_accepted"] is not None:
        out["mtp_mean_accept"] = out["spec_accepted"] / out["spec_rounds"]
    if positions := _spec_accepted_by_position(mb, ma):
        out["spec_accepted_by_position"] = positions
    if out["seconds"] and out["generation_tokens"] is not None:
        out["output_tokens_per_s"] = out["generation_tokens"] / out["seconds"]
        out["total_tokens_per_s"] = (out["generation_tokens"] + (out["prompt_tokens"] or 0)) / out["seconds"]
    return out


def terminal_diff(before: dict, after: dict) -> dict:
    """Validate an exclusive session's idle terminal scrape before counting tokens."""
    initial, final = before["metrics"], after["metrics"]
    start = initial.get("process_start_time_seconds")
    if start is None or not math.isfinite(start) or final.get("process_start_time_seconds") != start:
        raise CounterReset("terminal scrape does not identify the original vLLM process")
    for gauge in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
        samples = _series(final, gauge)
        if not samples or any(value != 0 for value in samples.values()):
            raise ValueError("terminal scrape must show zero running and zero waiting requests")

    counter_name = NAMES["generation_tokens"][0]
    initial_tokens, final_tokens = _series(initial, counter_name), _series(final, counter_name)
    if (not initial_tokens or not initial_tokens.keys() <= final_tokens.keys()
            or any(not math.isfinite(n) or n < 0 for n in (*initial_tokens.values(), *final_tokens.values()))
            or any(final_tokens[key] < value for key, value in initial_tokens.items())):
        raise CounterReset("generation counter is missing, invalid or regressed")
    return diff(before, after)


def summary_line(d: dict) -> str:
    """One line for REPORT.md."""
    def f(x, fmt):
        return "n/a" if x is None else format(x, fmt)
    ttft, tpot, e2e = d.get("ttft_s") or {}, d.get("tpot_s") or {}, d.get("e2e_s") or {}
    parts = [f"vLLM {d.get('version') or '?'}",
             f"{f(d.get('requests'), '.0f')} requests",
             f"{f(d.get('prompt_tokens'), '.0f')} prompt / {f(d.get('generation_tokens'), '.0f')} output tokens",
             f"output {f(d.get('output_tokens_per_s'), '.1f')} tok/s",
             f"prefix-cache hit rate {f(d.get('prefix_hit_rate'), '.1%')}",
             f"TTFT p50 {f(ttft.get('p50'), '.2f')} s",
             f"TPOT mean {f(tpot.get('mean'), '.4f')} s",
             f"request p50/p90 {f(e2e.get('p50'), '.0f')}/{f(e2e.get('p90'), '.0f')} s"]
    if d.get("spec_acceptance") is not None:
        parts.append(f"MTP acceptance {d['spec_acceptance']:.1%}")
    return "Server (vLLM /metrics): " + ", ".join(parts) + "."


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("snapshot")
    s.add_argument("out")
    s.add_argument("--url", default=None)
    d = sub.add_parser("diff")
    d.add_argument("before")
    d.add_argument("after")
    args = p.parse_args()
    if args.cmd == "snapshot":
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(snapshot(args.url), fh)
    else:
        with open(args.before, encoding="utf-8") as fb, open(args.after, encoding="utf-8") as fa:
            result = diff(json.load(fb), json.load(fa))
        print(json.dumps(result, indent=1))
        print(summary_line(result))


if __name__ == "__main__":
    main()
