"""Append scalar results from a replay or scored benchmark JSON artifact."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from common.paths import REPO_ROOT
from profiling.checkpoints import lock_file, read_json


LEGACY_FIELDS = (
    "run_id", "timestamp", "git_sha", "track", "step_name", "layer", "change_summary", "harness_flags",
    "serving_preset", "concurrency", "prefix_cache", "mtp_steps", "split", "n_items", "calls_per_q",
    "total_in_tokens", "total_out_tokens", "ttft_p50_ms", "tpot_p50_ms", "mtp_mean_accept", "prefix_hit_rate",
    "kv_preemptions", "peak_vram_gb", "wall_clock_s", "closeness", "paired_w_t_l", "exact_match",
    "est_cost_per_q", "verdict", "round2_skip_rate", "round2_skip_count",
    "client_out_tokens", "engine_out_tokens", "per_call_context_p50_tokens",
    "per_call_context_p95_tokens", "max_observed_context_tokens", "finish_reasons",
    "client_timeouts", "provisioning_model", "vm_zone", "hourly_vm_usd",
    "historical_spot_hourly_usd", "spot_equivalent_cost_per_q", "vm_machine_type",
)


PHASE3_FIELDS = (
    "max_model_len", "max_num_seqs", "cuda_graphs", "startup_kv_tokens", "startup_kv_max_tokens",
    "priming_kv_tokens",
    "output_tokens_per_second", "queue_p95_s", "ttft_p95_ms", "tpot_p95_ms",
    "est_cost_per_1k_out_tokens", "closeness_shared_no_error", "shared_no_error_n",
    "paired_delta_closeness", "paired_delta_vs_a3", "completed_no_error", "error_breakdown",
    "per_call_context_count", "resumed", "client_connection_errors", "context_rejection_attempts",
    "actual_billed_usd_per_q",
)
WAVE2C_FIELDS = (
    "peak_running", "peak_waiting", "queue_observations", "a5_compaction_count",
    "preflight_error_attempts", "terminal_preflight_failures", "transport_rejection_attempts",
)
FIELDS = LEGACY_FIELDS + PHASE3_FIELDS + WAVE2C_FIELDS
STRUCTURED_FIELDS = ("error_breakdown", "a5_compaction_count")


def scale(value: float | None, factor: float) -> float | None:
    return value * factor if value is not None else None


def measurement(source: dict | list, run_id: str) -> dict:
    if isinstance(source, list):
        matches = [row for row in source if row["Run"] == run_id]
        if len(matches) != 1 or matches[0]["track"] != 2:
            raise ValueError("expected one Track 2 report row with this run ID")
        row = matches[0]
        return {
            **{key: row[key] for key in ("track", "timestamp", "git_sha", "split", "prefix_cache",
                                        "calls_per_q", "total_in_tokens", "total_out_tokens", "paired_w_t_l")},
            "harness_flags": json.dumps(row["harness_flags"]),
            "serving_preset": row["Preset"], "concurrency": row["Clients"],
            "mtp_steps": row["mtp_steps"], "n_items": row["attempted_questions"],
            "ttft_p50_ms": scale(row["TTFT p50 s"], 1000), "tpot_p50_ms": scale(row["TPOT p50 s"], 1000),
            "mtp_mean_accept": row["MTP mean accepted"], "prefix_hit_rate": row["Prefix hit rate"],
            "kv_preemptions": row["Server preemptions"], "peak_vram_gb": scale(row["GPU peak MiB"], 1 / 1024),
            "wall_clock_s": row["Batch s"], "closeness": row["Closeness"],
            "exact_match": row["Exact"], "est_cost_per_q": row["Est. compute USD/q"],
            **{key: row.get(key) for key in (
                "round2_skip_rate", "round2_skip_count", "client_out_tokens", "engine_out_tokens",
                "per_call_context_p50_tokens", "per_call_context_p95_tokens", "max_observed_context_tokens",
                "client_timeouts", "provisioning_model", "vm_zone", "hourly_vm_usd",
                "historical_spot_hourly_usd", "spot_equivalent_cost_per_q", "vm_machine_type",
            )},
            **{key: row[key] for key in (*PHASE3_FIELDS, *WAVE2C_FIELDS)
               if key in row and key not in STRUCTURED_FIELDS},
            **{key: json.dumps(row[key], sort_keys=True) for key in STRUCTURED_FIELDS
               if row.get(key) is not None},
            "paired_delta_closeness": row.get("paired_delta_closeness", row.get("Paired Δ Closeness")),
            "finish_reasons": json.dumps(row["finish_reasons"], sort_keys=True) if row.get("finish_reasons") else None,
        }
    if source.get("track") != 1:
        raise ValueError("expected a Track 1 replay JSON artifact")
    server = source["vllm"]
    return {
        **{key: source[key] for key in ("track", "timestamp", "git_sha", "serving_preset", "concurrency",
                                       "prefix_cache", "mtp_steps", "split", "peak_vram_gb")},
        "n_items": source["requests"], "total_in_tokens": sum(row["prompt_tokens"] for row in source["rows"]),
        "total_out_tokens": source["engine_out_tokens"],
        "ttft_p50_ms": scale((server.get("ttft_s") or {}).get("p50"), 1000),
        "tpot_p50_ms": scale((server.get("tpot_s") or {}).get("p50"), 1000),
        "mtp_mean_accept": server.get("mtp_mean_accept"), "prefix_hit_rate": server.get("prefix_hit_rate"),
        "kv_preemptions": server.get("preemptions"), "wall_clock_s": source["batch_seconds"],
        **{key: source[key] for key in (*PHASE3_FIELDS, "peak_running", "peak_waiting") if key in source},
        **{key: source[key] for key in ("client_out_tokens", "engine_out_tokens", "max_observed_context_tokens")
           if key in source},
        "startup_kv_tokens": source.get("startup_kv_tokens", source.get("available_kv_tokens")),
        "queue_p95_s": (server.get("queue_s") or {}).get("p95"),
        "ttft_p95_ms": scale((server.get("ttft_s") or {}).get("p95"), 1000),
        "tpot_p95_ms": scale((server.get("tpot_s") or {}).get("p95"), 1000),
    }


def append(path: Path, row: dict) -> None:
    with path.open("r+", newline="", encoding="utf-8") as handle:
        lock_file(handle)
        reader = csv.DictReader(handle)
        fields = tuple(reader.fieldnames or ())
        if fields not in (FIELDS, LEGACY_FIELDS + PHASE3_FIELDS, LEGACY_FIELDS):
            raise ValueError("ledger header differs from the experiment schema")
        if any(entry["run_id"] == row["run_id"] for entry in reader):
            raise ValueError(f"run ID already recorded: {row['run_id']}")
        handle.seek(0, os.SEEK_END)
        optional = set(PHASE3_FIELDS + WAVE2C_FIELDS) - set(fields)
        row = {key: value for key, value in row.items() if key not in optional}
        csv.DictWriter(handle, fieldnames=fields, lineterminator="\n").writerow(row)
        handle.flush()
        os.fsync(handle.fileno())


def upgrade_wave2c_schema(path: Path) -> None:
    """Add nullable aggregate columns to the finalized Phase 3 ledger before Wave 2C publication."""
    original = path.read_bytes()
    header, separator, records = original.partition(b"\n")
    ending = b"\r" if header.endswith(b"\r") else b""
    if header.rstrip(b"\r") == ",".join(FIELDS).encode():
        return
    if not separator or header.rstrip(b"\r") != ",".join(LEGACY_FIELDS + PHASE3_FIELDS).encode():
        raise ValueError("expected the Phase 3 ledger header")
    # Use csv.reader for multiline quoted fields, then append empty columns to each logical row.
    import io

    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator=(ending + separator).decode())
    writer.writerow(FIELDS)
    for row in csv.reader(io.StringIO(records.decode(), newline="")):
        if len(row) != len(LEGACY_FIELDS + PHASE3_FIELDS):
            raise ValueError("cannot upgrade a malformed Phase 3 ledger row")
        writer.writerow(row + [""] * len(WAVE2C_FIELDS))
    # Keep the source intact if validation fails. This one-time worktree migration runs before appends.
    path.write_text(output.getvalue(), encoding="utf-8", newline="")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--step-name", required=True)
    parser.add_argument("--layer", choices=("harness", "serving", "joint"), required=True)
    parser.add_argument("--change-summary", required=True)
    parser.add_argument("--verdict", required=True)
    parser.add_argument("--ledger", type=Path, default=REPO_ROOT / "serving/experiments/LEDGER.csv")
    args = parser.parse_args()
    source = read_json(args.source)
    row = measurement(source, args.run_id)
    verdict = args.verdict
    if isinstance(source, list):
        report = next(entry for entry in source if entry["Run"] == args.run_id)
        if report["resumed"]:
            verdict += " (resumed)"
        if report["attempted_questions"] != report["completed_questions"]:
            verdict += " (incomplete)"
    append(args.ledger, row | {
        "run_id": args.run_id, "step_name": args.step_name, "layer": args.layer,
        "change_summary": args.change_summary, "verdict": verdict,
    })


if __name__ == "__main__":
    main()
