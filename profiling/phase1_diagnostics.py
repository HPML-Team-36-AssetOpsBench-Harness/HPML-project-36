"""Summarize saved Train/Val serving evidence without emitting raw content."""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
VAL = ("val-bf16-base-c4-frozen-v1", "val-bf16-prefix-cold-c4-frozen-v2")
VAL_LOGS = (
    ("val-paired-spot-server-evidence", "base-20261127-085257"),
    ("approved-extension-spot-server-evidence", "prefix-20261127-175037"),
)
PAIR_FIELDS = (
    "stage", "ids", "backend", "threads", "scorer_revision", "harness_revision",
    "harness_diff_sha256", "harness_flags", "tags_sha256", "examples_sha256",
)
TOKEN_FIELDS = ("input_tokens", "output_tokens")
LEGACY_SUMMARIES = {
    "bf16-diagnostic-virginia-capped", "examples-serving-train-frozen-v1",
    "examples-sonnet5-candidates-01", "examples-sonnet55-candidates-02",
}
LEGACY_REPLAY_HASHES = {
    "c1bbc46d4fef2e8216cdaadae0409cab3e818109fa10f95b068bedba4069f411",
    "b6a2e25e38278b5762f91d08c8f66aae1f137d363f72ef5ef5d8883cf5d1f8d3",
}
PREDICTION_FILE = re.compile(r"(\d+)_r(\d+)\.(?:json|error\.txt)\Z")
NETWORK_ERROR = re.compile(r"timed out|APITimeoutError|TimeoutError|APIConnectionError|"
                           r"connection reset|broken pipe|channel \d+: open failed", re.I)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def emit(label: str, value: dict | list) -> None:
    print(json.dumps({"table": label, "data": value}, sort_keys=True, allow_nan=False))


def allowed_splits() -> dict[str, str]:
    splits = read_json(ROOT / "splits/splits.json")
    return {str(sid): split for split in ("train", "val") for sid in splits[split]}


def summary_rows(path: Path, allowed: dict[str, str]) -> list[dict]:
    # Refuse a mixed run before opening its summary. The checked manifests and
    # filenames are inventories only and contain no question or response text.
    ids = {
        match[1] for item in path.iterdir()
        if (match := PREDICTION_FILE.fullmatch(item.name))
    }
    manifest = path / "serving_run.json"
    if manifest.is_file():
        meta = read_json(manifest)
        if meta.get("stage") == "test" or not meta.get("ids"):
            return []
        ids.update(map(str, meta["ids"]))
    elif path.name not in LEGACY_SUMMARIES:
        return []
    if not ids or not ids <= allowed.keys():
        return []
    with (path / "summary.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if any(str(row["scenario_id"]) not in ids for row in rows):
        raise ValueError("Summary disagrees with the verified run inventory")
    return [row for row in rows if "calls" in row]


def verify_pair(root: Path, names: tuple[str, str], allowed: dict[str, str], split: str) -> tuple[dict, dict]:
    paths = [root / name for name in names]
    left, right = [read_json(path / "serving_run.json") for path in paths]
    setups = (("base", "disabled"), ("prefix", "cold")) if split == "val" else (
        ("prefix", "cold"), ("fp8", "cold")
    )
    cohort = {sid for sid, name in allowed.items() if name == split}
    expected_size = len(cohort) if split == "val" else 10
    for meta, setup in zip((left, right), setups):
        ids = set(map(str, meta["ids"]))
        if (meta["stage"] != split or (meta["preset"], meta["cache_state"]) != setup
                or len(ids) != len(meta["ids"]) or len(ids) != expected_size or not ids <= cohort):
            raise ValueError("Unexpected pair configuration or split")
    mismatches = [field for field in PAIR_FIELDS if left[field] != right[field]]
    if mismatches:
        raise ValueError(f"Pair disagrees on {', '.join(mismatches)}")
    digests = [read_json(path / "input_digests.json") for path in paths]
    if digests[0] != digests[1] or set(digests[0]) != set(map(str, left["ids"])):
        raise ValueError("Missing or mismatched input digests")

    def matched_rows(path: Path) -> dict:
        rows = summary_rows(path, allowed)
        expected = {(str(sid), 0) for sid in left["ids"]}
        actual = {(str(row["scenario_id"]), row["rep"]) for row in rows}
        if len(rows) != len(expected) or actual != expected:
            raise ValueError("Pair lacks exactly one completed attempt per scenario")
        return {str(row["scenario_id"]): row for row in rows}

    return matched_rows(paths[0]), matched_rows(paths[1])


def result_stats(path: Path, rows: dict) -> dict:
    metrics = read_json(path / "vllm_metrics.json")
    timing = read_json(path / "batch_timing.json")
    client_output = sum(row["output_tokens"] for row in rows.values())
    engine_output = metrics.get("generation_tokens")
    tpot = (metrics.get("tpot_s") or {}).get("mean")
    decode = metrics.get("decode_s") or {}
    return {
        "run": path.name,
        "wall_seconds": timing["seconds"],
        "wall_minutes": timing["seconds"] / 60,
        "client_calls": sum(row["calls"] for row in rows.values()),
        "client_output": client_output,
        "engine_output": engine_output,
        "engine_minus_client": engine_output - client_output if engine_output is not None else None,
        "engine_requests": metrics.get("requests"),
        "engine_length_requests": metrics.get("length_requests", (metrics.get("finish_reasons") or {}).get("length")),
        "engine_decode_p50_s": decode.get("p50"),
        "engine_decode_p90_s": decode.get("p90"),
        "engine_tpot_mean_ms": 1000 * tpot if tpot is not None else None,
        "mamba_cache_mode": (metrics.get("cache_config") or {}).get("mamba_cache_mode"),
        "prefix_hit_rate": metrics.get("prefix_hit_rate"),
        "preemptions": metrics.get("preemptions"),
        "closeness": mean(row["closeness"] for row in rows.values()),
        "exact": sum(row["strict"] for row in rows.values()),
        "errors": sum(bool(row.get("error")) for row in rows.values()),
        "visible_network_matches": len(NETWORK_ERROR.findall(
            (path / "harness.log").read_text(encoding="utf-8", errors="replace")
        )),
        "client_finish_reason_rows": sum("finish_reasons" in row for row in rows.values()),
    }


def val_server_evidence(root: Path, name: str, evidence: str, stem: str) -> dict:
    """Check access counts and integrate logged throughput over complete intervals."""
    timing = read_json(root / name / "batch_timing.json")
    start = datetime.fromtimestamp(timing["started_at"], UTC)
    end = datetime.fromtimestamp(timing["ended_at"], UTC)
    directory = root / evidence
    server = (directory / "serve_logs" / f"{stem}.log").read_text(encoding="utf-8")
    statuses = re.findall(r'POST /v1/chat/completions HTTP/[\d.]+" (\d+)', server)
    kv_size = re.search(r"GPU KV cache size: ([\d,]+) tokens", server)
    samples = []
    for stamp, rate in re.findall(
        r"(\d\d-\d\d \d\d:\d\d:\d\d).*?Avg generation throughput: ([\d.]+)", server
    ):
        timestamp = datetime.strptime(f"{start.year}-{stamp}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
        samples.append((timestamp, float(rate)))
    full_intervals = [
        ((current - previous).total_seconds(), rate)
        for (previous, _), (current, rate) in zip(samples, samples[1:])
        if start <= previous <= current <= end
    ]
    tunnel = (directory / "tunnel.log").read_text(encoding="utf-8", errors="replace")
    return {
        "run": name, "server_http_statuses": dict(Counter(statuses)),
        "server_kv_capacity_tokens": int(kv_size[1].replace(",", "")) if kv_size else None,
        "explicit_server_aborts": len(re.findall(r"aborted request", server, re.I)),
        "throughput_sample_seconds": sum(seconds for seconds, _ in full_intervals),
        "integrated_generation_tokens_approx": round(sum(seconds * rate for seconds, rate in full_intervals)) if full_intervals else None,
        "tunnel_network_matches_unscoped": len(NETWORK_ERROR.findall(tunnel)),
    }


def val_report(root: Path, allowed: dict[str, str]) -> None:
    off, on = verify_pair(root, VAL, allowed, "val")
    commands = [
        shlex.split((root / evidence / "serve_logs" / f"{stem}.cmd").read_text(encoding="utf-8"))
        for evidence, stem in VAL_LOGS
    ]
    disabled, enabled = "--no-enable-prefix-caching", "--enable-prefix-caching"
    if disabled not in commands[0] or [enabled if arg == disabled else arg for arg in commands[0]] != commands[1]:
        raise ValueError("Saved Val commands differ by more than prefix mode")
    emit("val_arms", [result_stats(root / name, rows) for name, rows in zip(VAL, (off, on))])
    emit("val_server", [val_server_evidence(root, name, *evidence) for name, evidence in zip(VAL, VAL_LOGS)])
    prefix_partial = root / "val-bf16-prefix-cold-c4-frozen-v1/diagnostic-latest.json"
    if prefix_partial.is_file():
        snapshot = read_json(prefix_partial)["metrics"]
        measured = {
            name: sum(values) if (values := [
                value for key, value in snapshot.items() if key.startswith(f"vllm:{name}" + "{")
            ]) else None
            for name in ("generation_tokens_total", "request_generation_tokens_sum",
                         "request_generation_tokens_count", "num_requests_running")
        }
        measured["generation_outside_finished_histogram"] = (
            measured["generation_tokens_total"] - measured["request_generation_tokens_sum"]
            if all(measured[name] is not None for name in ("generation_tokens_total", "request_generation_tokens_sum"))
            else None
        )
        finish_reasons = Counter()
        for key, value in snapshot.items():
            if key.startswith("vllm:request_success_total{") and (
                match := re.search(r'finished_reason="([^"]+)"', key)
            ):
                finish_reasons[match[1]] += value
        measured["finish_reasons"] = dict(finish_reasons)
        emit("val_interrupted_prefix_snapshot", measured)
    emit("val_pairs", [
        {
            "id": sid,
            **{field: [off[sid][field], on[sid][field]] for field in
               ("calls", "seconds", "input_tokens", "output_tokens", "closeness")},
        }
        for sid in sorted(off, key=int)
    ])


def code_shape(prediction: dict) -> str | None:
    code = prediction.get("code") or ""
    if not code:
        return None
    try:
        return ast.dump(ast.parse(code))
    except (SyntaxError, ValueError):
        return None


def regression(paths: tuple[Path, Path], sid: str, control: dict, candidate: dict, length_requests: int | None) -> dict:
    before_file = paths[0] / f"{sid}_r{control['rep']}.json"
    before = read_json(before_file) if before_file.is_file() else {}
    after_file = paths[1] / f"{sid}_r{candidate['rep']}.json"
    after = read_json(after_file) if after_file.is_file() else {}
    error = str(candidate.get("error") or after.get("aggregation_error") or "")
    error_type = re.search(r"\b([A-Za-z]+Error):", error)
    finish_reasons = candidate.get("finish_reasons")
    length = (finish_reasons or {}).get("length", 0)
    before_code, after_code = code_shape(before), code_shape(after)
    tail = (after.get("code") or "").splitlines()[-24:]
    repeated_tail = len(tail) >= 12 and Counter(tail).most_common(1)[0][1] >= len(tail) * 0.75
    if length and repeated_tail:
        category = "repetition_loop"
    elif length:
        category = "length_finish"
    elif error:
        category = "python_syntax" if (error_type and error_type[1] in {
            "SyntaxError", "IndentationError", "TabError",
        }) or (after.get("code") and after_code is None) else "execution_or_aggregation_error"
    elif candidate.get("counted") == 0:
        category = "empty_count"
    elif not before or not after or after_code is None:
        category = "insufficient_evidence"
    else:
        category = "wrong_result_filter_or_tag_possible"
    control_keys = {item["key"]: item["closeness"] for item in control.get("keys", [])}
    return {
        "classification": category,
        "error_type": error_type[1] if error_type else None,
        "engine_length_requests_batch": length_requests,
        "client_length_finishes": length if finish_reasons is not None else None,
        "code_ast_changed": before_code != after_code if before_code is not None and after_code is not None else None,
        "repeat_signature_saved_code": repeated_tail,
        "counts": [control.get("counted"), candidate.get("counted")],
        "keys_worse": sum(
            item["closeness"] < control_keys[item["key"]] - 1e-12
            for item in candidate.get("keys", []) if item["key"] in control_keys
        ),
    }


def launch_flags(root: Path, pair: int, names: tuple[str, str]) -> dict:
    evidence = root / f"precision-train10-spot-p{pair}-a1-server-evidence"
    control, candidate = [shlex.split((evidence / f"{name}.cmd").read_text(encoding="utf-8")) for name in names]
    index = candidate.index("--quantization")
    if candidate[index + 1] != "fp8" or control != candidate[:index] + candidate[index + 2:]:
        raise ValueError("Saved precision commands differ by more than online FP8")
    flags = ("--quantization", "--dtype", "--revision", "--tokenizer-revision",
             "--max-model-len", "--gpu-memory-utilization", "--max-num-seqs",
             "--generation-config", "--seed")
    return {flag: candidate[candidate.index(flag) + 1] if flag in candidate else None for flag in flags} | {
        flag: flag in candidate for flag in ("--enable-prefix-caching", "--quantization-config",
                                             "--kv-cache-dtype", "--speculative-config")
    }


def precision_report(root: Path, allowed: dict[str, str]) -> None:
    all_scores: list[list[float]] = [[], []]
    categories: Counter[str] = Counter()
    for pair in (1, 2, 3):
        names = (f"precision-p{pair}-bf16-train", f"precision-p{pair}-fp8-train")
        pair_paths = tuple(root / name for name in names)
        bf16, fp8 = verify_pair(root, names, allowed, "train")
        candidate_command = launch_flags(root, pair, names)
        arms = [result_stats(path, arm) for path, arm in zip(pair_paths, (bf16, fp8))]
        rows = []
        for sid in sorted(bf16, key=int):
            control, candidate = bf16[sid], fp8[sid]
            scores = [control["closeness"], candidate["closeness"]]
            for group, score in zip(all_scores, scores):
                group.append(score)
            delta = scores[1] - scores[0]
            row = {"id": sid, "closeness": scores, "delta": delta,
                   "out_tokens": [control["output_tokens"], candidate["output_tokens"]]}
            if delta < -1e-12:
                row.update(regression(pair_paths, sid, control, candidate, arms[1]["engine_length_requests"]))
                categories[row["classification"]] += 1
            rows.append(row)
        emit("precision_pair", {"pair": pair, "arms": arms, "verified_fp8_flags": candidate_command, "rows": rows,
                                "w_t_l": [sum(row["delta"] > 1e-12 for row in rows),
                                          sum(abs(row["delta"]) <= 1e-12 for row in rows),
                                          sum(row["delta"] < -1e-12 for row in rows)]})
    means = [mean(group) for group in all_scores]
    emit("precision_pooled", {"means": means, "delta": means[1] - means[0], "regressions": dict(categories)})


def percentiles(values: list[int]) -> dict:
    ordered = sorted(values)
    return {label: ordered[math.ceil(rank * len(ordered)) - 1] if ordered else None
            for label, rank in (("p50", 0.50), ("p95", 0.95), ("max", 1))}


def context_report(root: Path, allowed: dict[str, str]) -> None:
    groups = defaultdict(list)
    run_names = defaultdict(set)
    skipped = 0
    for summary in root.rglob("summary.jsonl"):
        rows = summary_rows(summary.parent, allowed)
        if not rows:
            skipped += 1
        for row in rows:
            has_usage = row["calls"] > 0 and all((row.get(field) or 0) > 0 for field in TOKEN_FIELDS)
            if not has_usage and row.get("max_observed_context_tokens") is None:
                continue
            split = allowed[str(row["scenario_id"])]
            for group in (split, "pooled"):
                groups[group].append(row)
                run_names[group].add(summary.parent)
    for group, rows in groups.items():
        totals = [(row.get("input_tokens") or 0, row.get("output_tokens") or 0) for row in rows]
        single_calls = [tokens for row, tokens in zip(rows, totals) if row["calls"] == 1 and all(tokens)]
        bounds = [
            (row["max_observed_context_tokens"], row["max_observed_context_tokens"])
            if row.get("max_observed_context_tokens") is not None else
            (math.ceil(sum(tokens) / row["calls"]), sum(tokens))
            for tokens, row in zip(totals, rows)
        ]
        lower = max(bound[0] for bound in bounds)
        upper = max(bound[1] for bound in bounds)
        emit("harness_context", {
            "split": group, "runs": len(run_names[group]), "question_attempts": len(rows),
            "reported_calls": sum(row["calls"] for row in rows), "single_call_attempts": len(single_calls),
            "per_call_exact_from_single_call_attempts": {
                "input": percentiles([i for i, _ in single_calls]),
                "output": percentiles([o for _, o in single_calls]),
                "total": percentiles([i + o for i, o in single_calls]),
            },
            "client_observed_max_total_lower_bound": lower, "client_observed_max_total_upper_bound": upper,
            "per_response_max_rows": sum(row.get("max_observed_context_tokens") is not None for row in rows),
            "max_from_per_response_telemetry": max(
                (row["max_observed_context_tokens"] for row in rows if row.get("max_observed_context_tokens") is not None),
                default=None,
            ),
            "unverified_summary_files_skipped": skipped,
        })
    # The exact replay files use dedicated Train-only benchmark names and schemas.
    replays = sorted(root.glob("**/precision-p[123]-*-replay.json"))
    replays.extend(sorted(root.glob("**/replay-budget-*.json")))
    for path in replays:
        replay = read_json(path)
        split = replay.get("split")
        if split != "train" and (split is not None or replay.get("request_sha256") not in LEGACY_REPLAY_HASHES):
            continue
        rows = replay.get("rows") or []
        fixed_tokens = replay.get("tokens_per_request")
        if not rows or fixed_tokens is None:
            continue
        counters = replay["vllm"]
        if (len(rows) != counters["requests"] or len(rows) * fixed_tokens != counters["generation_tokens"]
                or any(row.get("output_tokens", fixed_tokens) != fixed_tokens for row in rows)):
            raise ValueError("Fixed replay disagrees with engine totals")
        emit("train_fixed_replay_context", {
            "run": path.name, "request_sha256": replay["request_sha256"], "calls": len(rows),
            "input": percentiles([row["prompt_tokens"] for row in rows]),
            "output": percentiles([fixed_tokens] * len(rows)),
            "total": percentiles([row["prompt_tokens"] + fixed_tokens for row in rows]),
        })
    startup_log = root / VAL_LOGS[0][0] / "serve_logs/mtp-20261127-082238.log"
    if startup_log.is_file():
        match = re.search(
            r"max seq len \((\d+)\), \(([\d.]+) GiB KV cache is needed, "
            r"which is larger than the available KV cache memory \(([\d.]+) GiB\).*?"
            r"estimated maximum model length is (\d+)",
            startup_log.read_text(encoding="utf-8"), re.S,
        )
        if match:
            emit("historical_bf16_mtp_kv_failure", {
                "max_model_len": int(match[1]), "needed_kv_gib": float(match[2]),
                "available_kv_gib": float(match[3]), "estimated_max_model_len": int(match[4]),
            })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("val", "precision", "context", "all"))
    parser.add_argument("--root", type=Path, default=os.getenv("HARNESS_OUT_DIR"))
    args = parser.parse_args()
    if args.root is None or not args.root.is_dir():
        parser.error("Set HARNESS_OUT_DIR or supply an existing --root")
    root = args.root.resolve()
    if root == ROOT or ROOT in root.parents:
        parser.error("The private run directory must be outside the repository")
    allowed = allowed_splits()
    for section, report in (("val", val_report), ("precision", precision_report), ("context", context_report)):
        if args.section in (section, "all"):
            report(root, allowed)


if __name__ == "__main__":
    main()
