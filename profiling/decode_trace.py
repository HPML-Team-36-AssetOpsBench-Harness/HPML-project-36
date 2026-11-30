"""Summarize device activity in decode-only regions of a vLLM Torch trace."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import sqlite3
from statistics import mean, median, quantiles


STEP = re.compile(r"execute_context_(\d+)\(\d+\)_generation_(\d+)\(\d+\)")
DEVICE_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}
HARDWARE_METRICS = (
    "DRAM Read Bandwidth [Throughput %]", "DRAM Write Bandwidth [Throughput %]",
    "SMs Active [Throughput %]", "SM Issue [Throughput %]", "Tensor Active [Throughput %]",
)
Span = tuple[float, float]


def merge(spans: list[Span]) -> list[Span]:
    result: list[Span] = []
    for start, end in sorted(spans):
        if result and start <= result[-1][1]:
            result[-1] = result[-1][0], max(result[-1][1], end)
        else:
            result.append((start, end))
    return result


def intersect(left: list[Span], right: list[Span]) -> list[Span]:
    """Intersect two sorted lists of disjoint intervals."""
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        if max(a, c) < min(b, d):
            result.append((max(a, c), min(b, d)))
        if b <= d:
            i += 1
        else:
            j += 1
    return result


def span(event: dict) -> Span:
    return event["ts"], event["ts"] + event["dur"]


def duration(spans: list[Span]) -> float:
    return sum(end - start for start, end in spans)


def uncovered(windows: list[Span], covered: list[Span]) -> list[Span]:
    result = []
    active = intersect(windows, covered)
    index = 0
    for start, end in windows:
        cursor = start
        while index < len(active) and active[index][0] < end:
            lo, hi = active[index]
            if lo > cursor:
                result.append((cursor, lo))
            cursor = hi
            index += 1
        if cursor < end:
            result.append((cursor, end))
    return result


def decode_windows(events: list[dict]) -> tuple[list[Span], Counter]:
    """Include inter-step gaps inside consecutive pure-decode GPU ranges."""
    cpu_steps = []
    gpu_spans: dict[int, list[Span]] = {}
    for event in events:
        if not (step := STEP.fullmatch(event.get("name", ""))):
            continue
        external_id = event.get("args", {}).get("External id")
        if external_id is None:
            continue
        category = event.get("cat")
        if category == "user_annotation":
            context, generation = map(int, step.groups())
            cpu_steps.append((event["ts"], external_id, context, generation))
        elif category == "gpu_user_annotation":
            gpu_spans.setdefault(external_id, []).append(span(event))

    windows = []
    mixed = []
    decode_steps: Counter = Counter()
    current = None
    for _, external_id, context, generation in sorted(cpu_steps):
        spans = gpu_spans.get(external_id, [])
        if context == 0 and generation > 0 and spans:
            decode_steps[generation] += 1
            start = min(a for a, _ in spans)
            end = max(b for _, b in spans)
            current = (start, end) if current is None else (min(current[0], start), max(current[1], end))
        else:
            mixed.extend(spans)
            if current is not None:
                windows.append(current)
                current = None
    if current is not None:
        windows.append(current)
    windows = uncovered(merge(windows), merge(mixed))
    if not windows:
        raise ValueError("Expected pure-decode GPU ranges matched to CPU step annotations")
    return windows, decode_steps


def summarize(trace: dict) -> dict:
    events = [e for e in trace["traceEvents"] if e.get("ph") == "X" and e.get("dur", 0) > 0]
    windows, step_counts = decode_windows(events)
    device = [e for e in events if e.get("cat") in DEVICE_CATEGORIES]
    active = intersect(windows, merge([span(e) for e in device]))
    elapsed = duration(windows)
    if not active or elapsed <= 0:
        raise ValueError("Expected CUDA device activities in the decode windows")
    idle = [end - start for start, end in uncovered(windows, active)]

    kernel_time: Counter = Counter()
    api_counts: Counter = Counter()
    for e in events:
        category = e.get("cat")
        if category == "kernel":
            usec = duration(intersect(windows, [span(e)]))
            if usec:
                kernel_time[e["name"]] += usec
        elif category in {"cuda_runtime", "cuda_driver"} and intersect(windows, [span(e)]):
            if re.match(r"(?:cuda|cu)(?:GraphLaunch|LaunchKernel|LaunchCooperativeKernel)", e["name"]):
                api_counts[e["name"]] += 1

    result = {
        "decode_steps_by_requests": dict(sorted(step_counts.items())),
        "decode_windows": len(windows),
        "decode_wall_ms": elapsed / 1000,
        "device_active_ms": duration(active) / 1000,
        "device_active_fraction": duration(active) / elapsed,
        "uncovered_ms": sum(idle) / 1000,
        "uncovered_gaps_ge_100us": sum(x >= 100 for x in idle),
        "uncovered_ms_in_gaps_ge_100us": sum(x for x in idle if x >= 100) / 1000,
        "largest_uncovered_gap_ms": max(idle, default=0) / 1000,
        "launch_api_calls_overlapping_decode_windows": dict(api_counts),
        "summed_kernel_ms": kernel_time.total() / 1000,
        "top_kernel_summed_ms": [[k, v / 1000] for k, v in kernel_time.most_common(12)],
    }
    if (base := trace.get("baseTimeNanoseconds")) is not None:
        result["decode_windows_epoch_ns"] = [[base + round(a * 1000), base + round(b * 1000)] for a, b in windows]
    return result


def summarize_hardware(path: Path, windows: list[list[int]]) -> dict:
    """Join Nsight samples to the same worker trace using the VM's UTC clock."""
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        (start_ns,), = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME")
        first, last = db.execute("SELECT MIN(timestamp), MAX(timestamp) FROM GPU_METRICS").fetchone()
        if first is None:
            raise ValueError("Nsight export contains no GPU samples")
        envelope = [(start_ns + first, start_ns + last + 1)]
        overlap = intersect(windows, envelope)
        if not overlap:
            raise ValueError("Nsight capture and Torch decode windows do not overlap")

        where = " OR ".join("(g.timestamp >= ? AND g.timestamp < ?)" for _ in overlap)
        bounds = [epoch - start_ns for interval in overlap for epoch in interval]
        metrics = {name: [] for name in HARDWARE_METRICS}
        for name, _, value in db.execute(
            "SELECT DISTINCT m.metricName, g.timestamp, g.value "
            "FROM GPU_METRICS g JOIN TARGET_INFO_GPU_METRICS m "
            "ON g.typeId = m.typeId AND g.metricId = m.metricId "
            f"WHERE {where}", bounds,
        ):
            if name in metrics:
                metrics[name].append(value)

    if any(len(values) < 2 for values in metrics.values()):
        raise ValueError("Nsight capture lacked enough samples for the requested AD10x metrics")
    return {
        "decode_window_capture_envelope_fraction": duration(overlap) / duration(windows),
        "metrics": {
            name: {"samples": len(values), "mean": mean(values), "p50": median(values),
                   "p90": quantiles(values, n=10, method="inclusive")[-1]}
            for name, values in metrics.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--nsys-sqlite", type=Path, help="GPU metrics from the same replay")
    args = parser.parse_args()
    opener = gzip.open if args.trace.suffix == ".gz" else open
    with opener(args.trace, "rt", encoding="utf-8") as f:
        stats = summarize(json.load(f))
    if args.nsys_sqlite:
        if "decode_windows_epoch_ns" not in stats:
            raise ValueError("Torch trace lacks the UTC clock base needed for Nsight alignment")
        stats["nsys_hardware"] = summarize_hardware(args.nsys_sqlite, stats["decode_windows_epoch_ns"])
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
