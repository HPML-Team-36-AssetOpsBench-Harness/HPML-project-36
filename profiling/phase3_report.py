"""Build Phase 3 aggregates from private run artifacts and render public ledger tables."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex
from statistics import mean
from tempfile import NamedTemporaryFile

from common.paths import REPO_ROOT
from profiling import checkpoints, experiment_ledger, serving_bench

EXPERIMENTS = REPO_ROOT / "serving/experiments"
LEDGER = EXPERIMENTS / "LEDGER.csv"
RESULTS = EXPERIMENTS.parent / "RESULTS.md"
SUMMARY = EXPERIMENTS / "PHASE3_SUMMARY.md"
ARMS = ("r0", "r0-a3", "r0-a3-mtp-warm")
ARM_LABELS = dict(zip(ARMS, ("R0", "R0 + A3", "Full co-design")))
CONTEXT_REJECTION = re.compile(r"badrequesterror[^\n]*maximum context length", re.I)
MATCH_FIELDS = (
    "stage", "ids", "harness_revision", "harness_diff_sha256", "scorer_revision", "tags_sha256",
    "examples_sha256", "decoding", "single_attempt_transport", "inputs", "vm",
)


def paired(candidate: dict, reference: dict) -> tuple[float, str]:
    deltas = [row["closeness"] - reference[key]["closeness"] for key, row in candidate.items()]
    wins = sum(value > 1e-12 for value in deltas)
    losses = sum(value < -1e-12 for value in deltas)
    return mean(deltas), f"{wins}/{len(deltas) - wins - losses}/{losses}"


def startup_evidence(evidence: Path, arm: str, work: list[dict], command_hash: str) -> tuple[int | None, int | None]:
    by_session = {}
    for path in evidence.glob(f"{arm}-attempt-*.startup.json"):
        record = checkpoints.read_json(path)
        if record["session"] is None:
            continue
        if record["session"] in by_session:
            raise ValueError("duplicate startup evidence for a work session")
        launch = path.with_name(path.name.replace(".startup.json", ".cmd"))
        command = launch.read_text(encoding="utf-8")
        if sha256(launch.read_bytes()).hexdigest() != command_hash:
            raise ValueError("startup command differs from the checkpoint manifest")
        argv = shlex.split(command)
        is_mtp = arm == ARMS[-1]
        assert argv[argv.index("--max-num-seqs") + 1] == ("4" if is_mtp else "16")
        if is_mtp:
            spec = json.loads(argv[argv.index("--speculative-config") + 1])
            assert spec["method"] == "mtp" and spec["num_speculative_tokens"] == 2
        else:
            assert "--speculative-config" not in argv
        by_session[record["session"]] = record["startup_kv_tokens"]
    values = [by_session.get(session["name"]) for session in work]
    if arm == ARMS[-1] and any(value is None or value < 70000 for value in values):
        raise ValueError("missing or below-threshold warm KV capacity for a measured session")
    if not values or any(value is None for value in values):
        return None, None
    return min(values), max(values)


def aggregate(evidence: Path) -> list[dict]:
    cleanup = checkpoints.read_json(evidence / "cleanup.json")
    assert cleanup["snapshot_absent"] and cleanup["resources"]
    assert all(
        resource["instance_absent"] and resource["boot_disk_absent"] if resource["kind"] == "vm" else resource["absent"]
        for resource in cleanup["resources"]
    )
    names = checkpoints.read_json(evidence / "matrix-complete.json")["run_names"]
    assert names == [f"{evidence.name}-{arm}" for arm in ARMS]
    frozen = checkpoints.read_json(evidence / "frozen-val.json")
    summaries = [serving_bench.report_row(name, None, None) for name in names]
    base_signature = summaries[0][2]
    assert len(frozen["ids"]) == len(set(frozen["ids"])) == 13
    expected_keys = {(sid, 0) for sid in frozen["ids"]}
    assert all(set(questions) == expected_keys for _, questions, _ in summaries)
    shared = {
        key for key in expected_keys
        if all(not questions[key].get("error") for _, questions, _ in summaries)
    }

    for arm, (result, questions, signature) in zip(ARMS, summaries, strict=True):
        is_mtp = arm == ARMS[-1]
        path = serving_bench.run_path(result["Run"])
        manifest = checkpoints.read_json(path / "serving_run.json")
        assert checkpoints.read_json(path / "latest_session.json")["complete"]
        assert all(signature[key] == base_signature[key] for key in MATCH_FIELDS)
        assert result["runner_diff_sha256"] == summaries[0][0]["runner_diff_sha256"]
        assert signature["stage"] == "val" and signature["single_attempt_transport"]
        assert signature["ids"] == frozen["ids"] and signature["inputs"] == frozen["inputs"]
        expected = list(serving_bench.HARNESS_FLAGS) + ["--vllm-single-attempt"]
        assert signature["harness_flags"] == expected + (["--a3-context-cap"] if arm != ARMS[0] else [])
        assert manifest["max_model_len"] == (32768 if is_mtp else 65536)
        assert result["Preset"] == ("mtp-no-prefix" if is_mtp else "base")
        assert not result["prefix_cache"] and result["Clients"] == 4
        command_hash = signature["server_command_sha256"]
        assert command_hash and (command_hash != base_signature["server_command_sha256"]) == is_mtp
        _, _, coverage = checkpoints.measurement(path)
        work = [session for session in coverage["sessions"] if session["started_work"]]
        assert work

        def total(key: str) -> float | None:
            values = [(session["vllm"] or {}).get(key) for session in work]
            return sum(values) if all(checkpoints.nonnegative_number(value) for value in values) else None

        breakdown = Counter(row.get("error_kind", "unclassified") for row in questions.values()
                            if row.get("error"))
        error_kinds = ("aggregation", "exception", "unclassified")
        errors = {kind: breakdown[kind] for kind in error_kinds if breakdown[kind]}
        other = sum(count for kind, count in breakdown.items() if kind not in errors)
        if other:
            errors["other"] = other
        rounds, accepted = total("spec_rounds"), total("spec_accepted")
        delta, wtl = paired(questions, summaries[0][1])
        kv_min, kv_max = startup_evidence(evidence, arm, work, command_hash)
        prime_kv = None
        if is_mtp:
            assert sha256((evidence / "mtp-prime.cmd").read_bytes()).hexdigest() == command_hash
            prime_log = (evidence / "mtp-prime.server.log").read_text(encoding="utf-8")
            capacity = re.findall(r"GPU KV cache size: ([\d,]+) tokens", prime_log)
            assert len(capacity) == 1
            prime_kv = int(capacity[0].replace(",", ""))
        result.update({
            "paired_w_t_l": wtl, "paired_delta_closeness": delta,
            "paired_delta_vs_a3": paired(questions, summaries[1][1])[0] if is_mtp else None,
            "closeness_shared_no_error": mean(questions[key]["closeness"] for key in sorted(shared)) if shared else None,
            "shared_no_error_n": len(shared), "completed_no_error": result["completed_questions"],
            "error_breakdown": errors,
            "context_rejection_attempts": sum(
                bool(CONTEXT_REJECTION.search(trace.read_text(encoding="utf-8")))
                for trace in path.glob("session-*/*.error.txt")
            ),
            "max_model_len": manifest["max_model_len"], "max_num_seqs": 4 if is_mtp else 16,
            "startup_kv_tokens": kv_min, "startup_kv_max_tokens": kv_max, "priming_kv_tokens": prime_kv,
            "mtp_steps": 2 if is_mtp else 0, "Server preemptions": total("preemptions"),
            "MTP mean accepted": accepted / rounds if rounds and accepted is not None else None,
            "actual_billed_usd_per_q": result["Actual USD/q"],
        })
    return [result for result, _, _ in summaries]


def read_ledger(path: Path) -> tuple[tuple[str, ...], list[dict]]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        return tuple(reader.fieldnames or ()), list(reader)


def enrich_replays(rows: list[dict], replay_dirs: tuple[Path, Path]) -> None:
    payloads = set()
    phases = dict(zip(("phase1b", "phase2b"), replay_dirs))
    for row in (row for row in rows if row["track"] == "1"):
        phase = row["run_id"].split("-", 1)[0]
        directory = phases[phase]
        arm = row["step_name"]
        replay = checkpoints.read_json(directory / f"{arm}.json")
        match = re.findall(r"GPU KV cache size: ([\d,]+) tokens",
                           (directory / f"{arm}.server.log").read_text(encoding="utf-8"))
        capacity = int(match[0].replace(",", "")) if len(match) == 1 else None
        server = replay["vllm"]
        assert replay["git_sha"] == row["git_sha"] and replay["requests"] == int(row["n_items"])
        assert replay["client_out_tokens"] == replay["engine_out_tokens"] == replay["requests"] * replay["tokens_per_request"]
        assert replay["batch_seconds"] == float(row["wall_clock_s"])
        assert server["preemptions"] == float(row["kv_preemptions"])
        assert capacity == replay.get("startup_kv_tokens", replay.get("available_kv_tokens"))
        payloads.add(replay["request_sha256"])
        row.update({key: replay[key] for key in (
            "max_model_len", "max_num_seqs", "cuda_graphs", "output_tokens_per_second",
            "client_out_tokens", "engine_out_tokens", "max_observed_context_tokens", "est_cost_per_1k_out_tokens",
        )})
        row.update({
            "startup_kv_tokens": capacity, "queue_p95_s": (server["queue_s"] or {}).get("p95"),
            "ttft_p95_ms": experiment_ledger.scale((server["ttft_s"] or {}).get("p95"), 1000),
            "tpot_p95_ms": experiment_ledger.scale((server["tpot_s"] or {}).get("p95"), 1000),
        })
    assert len(payloads) == 1


def format_value(raw: object, spec: str) -> str:
    if raw is None or raw == "":
        return "—"
    if spec == "counts":
        counts = json.loads(raw) if isinstance(raw, str) else raw
        return ", ".join(f"{name} {value}" for name, value in sorted(counts.items())) or "0"
    if spec == "text":
        return str(raw).replace("|", r"\|")
    return format(float(raw), spec)


def table(rows: list[dict], columns: tuple) -> str:
    headers = [title for title, _, _ in columns]
    cells = [headers, ["---"] * len(headers)]
    cells.extend([format_value(row.get(key), fmt) for _, key, fmt in columns] for row in rows)
    return "\n".join("| " + " | ".join(line) + " |" for line in cells)


def render(rows: list[dict]) -> str:
    system = [row | {"label": f"{row['run_id'].split('-', 1)[0]} · {row['step_name']}"}
              for row in rows if row["track"] == "1"]
    train = [row | {"label": row["step_name"]} for row in rows if row["track"] == "2" and row["split"] == "train"]
    val = [row | {"label": ARM_LABELS[row["step_name"]]}
           for row in rows if row["track"] == "2" and row["split"] == "val" and row["step_name"] in ARM_LABELS]

    def replay(arm):
        return next(row for row in system if row["label"] == f"phase2b · {arm}")

    base = replay("base-c4-s16")
    cold, warm = (replay(f"mtp2-c4-s4{suffix}") for suffix in ("", "-warm"))
    fp8 = replay("fp8-mtp2-c4-s4")
    cold_kv, warm_kv = (float(row["startup_kv_tokens"]) for row in (cold, warm))
    base_rate, warm_rate, fp8_rate = (float(row["output_tokens_per_second"]) for row in (base, warm, fp8))
    replay_table = table(system, (
        ("Replay", "label", "text"), ("C", "concurrency", ".0f"), ("Context", "max_model_len", ",.0f"),
        ("Max seqs", "max_num_seqs", ".0f"), ("Graphs", "cuda_graphs", "text"), ("Drafts", "mtp_steps", ".0f"),
        ("Startup KV", "startup_kv_tokens", ",.0f"), ("Preempts", "kv_preemptions", ".0f"),
        ("Queue p95 s", "queue_p95_s", ".2f"), ("TTFT p95 ms", "ttft_p95_ms", ".0f"),
        ("TPOT p95 ms", "tpot_p95_ms", ".2f"), ("Accepted/round", "mtp_mean_accept", ".2f"),
        ("Out tok/s", "output_tokens_per_second", ".2f"), ("USD/1K", "est_cost_per_1k_out_tokens", ".4f"),
    ))
    common = (("Arm", "label", "text"), ("N", "n_items", ".0f"), ("Closeness", "closeness", ".5f"))
    train_table = table(train, common + (
        ("W/T/L vs R0", "paired_w_t_l", "text"), ("Exact", "exact_match", "text"),
        ("Calls/Q", "calls_per_q", ".2f"), ("Client out", "client_out_tokens", ",.0f"),
        ("Max context", "max_observed_context_tokens", ",.0f"),
    ))
    quality = table(val, common + (
        ("Shared no-error N", "shared_no_error_n", ".0f"), ("Shared Closeness", "closeness_shared_no_error", ".5f"),
        ("Δ vs R0", "paired_delta_closeness", "+.5f"), ("Δ vs A3", "paired_delta_vs_a3", "+.5f"),
        ("W/T/L vs R0", "paired_w_t_l", "text"), ("Exact", "exact_match", "text"),
        ("No error", "completed_no_error", ".0f"), ("Scored errors", "error_breakdown", "counts"),
        ("Client timeouts", "client_timeouts", ".0f"), ("Scored connection errors", "client_connection_errors", ".0f"),
        ("Context rejects across attempts", "context_rejection_attempts", ".0f"),
    ))
    serving = table(val, (
        ("Arm", "label", "text"), ("Calls/Q", "calls_per_q", ".2f"), ("Client out", "client_out_tokens", ",.0f"),
        ("Engine out", "engine_out_tokens", ",.0f"), ("Contexts observed", "per_call_context_count", ".0f"),
        ("Max context", "max_observed_context_tokens", ",.0f"), ("Finishes", "finish_reasons", "counts"),
        ("Startup KV min", "startup_kv_tokens", ",.0f"), ("Startup KV max", "startup_kv_max_tokens", ",.0f"),
        ("Preempts", "kv_preemptions", ".0f"), ("Accepted/round", "mtp_mean_accept", ".2f"),
    ))
    cost = table(val, (
        ("Arm", "label", "text"), ("Resumed", "resumed", "text"), ("Active s", "wall_clock_s", ",.1f"),
        ("Actual-tier USD/Q est.", "est_cost_per_q", ".5f"),
        ("Same-region g2-standard-8 Spot USD/Q est.", "spot_equivalent_cost_per_q", ".5f"),
    ))
    summary = ""
    if val:
        assert len(val) == 3
        r0, a3, full = val
        serving_context = full["max_observed_context_tokens"]
        headroom = int(full["max_model_len"]) - int(serving_context) if serving_context else None
        total_calls = round(float(full["calls_per_q"]) * int(full["n_items"])) if full["calls_per_q"] else None
        observed_calls = full["per_call_context_count"]
        context = (f"The largest observed full co-design response context was {int(serving_context):,} tokens, "
                   f"leaving {headroom:,} tokens under the server limit. "
                   f"Context was measured for {observed_calls} of {total_calls} scored-attempt calls."
                   if serving_context else "Full co-design did not record response-context usage.")
        capacity_note = ""
        if r0["startup_kv_tokens"] != a3["startup_kv_tokens"]:
            capacity_note = (" The base arms used the same launch command with different measured startup KV capacity. "
                             "When an arm resumed, treat runtime comparisons as descriptive.")
        performance = ""
        if (a3["resumed"] == full["resumed"] == "False"
                and a3["wall_clock_s"] and full["wall_clock_s"]):
            elapsed_delta = float(full["wall_clock_s"]) / float(a3["wall_clock_s"]) - 1
            performance = f" Full co-design changed active wall time by {elapsed_delta:+.1%} versus R0 + A3."
        prime = int(full["priming_kv_tokens"])
        warm = int(full["startup_kv_tokens"])
        warmup = f" The Val setup repeated the startup change from {prime:,} to {warm:,} KV tokens."
        summary = (
            f"A3 changed mean Closeness by {float(a3['paired_delta_closeness']):+.5f} against R0. "
            f"The warm serving bundle changed it by {float(full['paired_delta_vs_a3']):+.5f} against R0 + A3. "
            f"These paired observations cover one batch per arm. {context}{capacity_note}{performance}{warmup}"
        )
    sections = [
        "<!-- phase3-ledger:start -->",
        "## Track 1 · System replay scaling",
        ("All rows use the same four frozen Train requests and 512 output tokens per request. "
         "Phase 1B tests graph capture, concurrency, context and draft width. Phase 2B tests the smaller "
         "sequence ceiling, compile-cache state, concurrency and precision."),
        replay_table,
        (f"The same BF16 MTP C4/S4 command reported **{cold_kv / 1000:.1f}K → {warm_kv / 1000:.1f}K startup "
         f"KV tokens ({warm_kv / cold_kv:.2f}×)** from cold to warm compile cache. Warm MTP reached "
         f"**{warm_rate:.2f} output tok/s**, {warm_rate / base_rate - 1:+.1%} over fresh BF16 base and "
         f"{warm_rate / fp8_rate:.1%} of selective FP8. Base and warm MTP each reached four running with no "
         "waiting before any replay request finished. Both had zero KV preemptions in replay. The Val matrix used BF16 throughout."),
        "## Track 2 · Train ablation and paired Val waterfall",
        "### 32-question Train ablation",
        train_table,
        ("Train isolated A3 and A1 on the 65,536-context BF16 base. A3 improved mean Closeness and reduced "
         "client output. A1 skipped no second rounds and lowered mean Closeness when added to A3."),
        "### 13-question Val quality",
        ("All arms use four clients and keep prefix caching disabled. R0 and R0 + A3 use the BF16 base at "
         "65,536 context. Full co-design adds two BF16 MTP drafts, the warm compile cache and a 32,768-token limit."),
        ("All-13 Closeness and exact include terminal scored errors. The shared no-error subset is the intersection "
         "across all three arms. W/T/L compares each row with R0 using a tie tolerance of 1e-12."),
        quality,
        "### Val serving and cost",
        serving,
        cost,
        summary,
        ("Client tokens cover the latest scored attempt. Engine tokens include abandoned and retried work when "
         "all working sessions have a validated counter. Cost estimates apply the published VM rate to measured "
         "active time per no-error completed question. Startup, disk, network, credits and invoiced charges are "
         "outside these estimates. A dash marks an unavailable or inapplicable value."),
        ("[Google Cloud G2 rates](https://cloud.google.com/products/compute/pricing/accelerator-optimized) · "
         "[Experiment ledger](experiments/LEDGER.csv)"),
        "<!-- phase3-ledger:end -->",
    ]
    return "\n\n".join(section for section in sections if section)


def phase_summary(rows: list[dict], verified_at: str) -> str:
    base, a3, full = rows
    return "\n".join((
        "# Phase 3 validation summary",
        "",
        "",
        "## Evidence",
        "",
        "- [Results tables](../RESULTS.md#track-1--system-replay-scaling) and [ledger](LEDGER.csv).",
        "- Phase 2A Train selected A3. Phase 3 kept A1 and selective FP8 out of the Val matrix.",
        "",
        "## Paired validation",
        "",
        f"- All-13 Closeness was {base['Closeness']:.5f} for R0, {a3['Closeness']:.5f} for R0 + A3,",
        f"  and {full['Closeness']:.5f} for the full co-design. The shared no-error cohort had",
        f"  {full['shared_no_error_n']} questions. See the score table for paired W/T/L and exact.",
        f"- Measured on one `{full['vm_machine_type']}` {full['provisioning_model']} L4 in `{full['vm_zone']}`.",
        f"  The warm BF16 MTP k=2 arm had {full['startup_kv_tokens']:,} startup KV tokens.",
        "- Use the full report to assess quality and cost before choosing the final Test configuration.",
        "- The ledger carries active timing, client and engine token coverage, finish reasons,",
        "  context, preemptions, acceptance and actual-tier and normalized Spot compute estimates.",
        "",
        "## Cleanup and resume",
        "",
        f"- Verified absence of temporary cloud resources at `{verified_at}` (UTC).",
        "- Session accounting uses validated active intervals and terminal engine snapshots.",
        "  Missing measurements remain blank. Private evidence stays outside Git.",
        "",
    ))


def atomic_text(path: Path, write) -> None:
    output = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    temporary = Path(output.name)
    try:
        with output:
            write(output)
            output.flush()
        temporary.chmod(path.stat().st_mode & 0o777)
        # Replace only after the handle is closed: Windows cannot rename an open file.
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def update(evidence: Path, phase1: Path, phase2: Path) -> None:
    summaries = aggregate(evidence)
    fields, history = read_ledger(LEDGER)
    if fields not in (experiment_ledger.LEGACY_FIELDS, experiment_ledger.LEGACY_FIELDS + experiment_ledger.PHASE3_FIELDS,
                      experiment_ledger.FIELDS):
        raise ValueError("unknown ledger schema")
    fields = experiment_ledger.FIELDS
    enrich_replays(history, (phase1, phase2))
    existing_rows = {row["run_id"]: row for row in history}

    def as_csv(row):
        return {key: "" if row.get(key) is None else str(row[key]) for key in fields}

    for arm, result in zip(ARMS, summaries, strict=True):
        row = experiment_ledger.measurement(summaries, result["Run"])
        row.update(run_id=result["Run"], step_name=arm, layer="joint" if arm == ARMS[-1] else "harness",
                   change_summary=ARM_LABELS[arm], verdict="Resumed Val" if result["resumed"] else "Completed Val")
        previous = existing_rows.get(row["run_id"])
        if previous is None:
            history.append(as_csv(row))
        elif as_csv(previous) != as_csv(row):
            raise ValueError("existing Val row differs from the verified artifacts")
    existing = RESULTS.read_text(encoding="utf-8")
    block = render([as_csv(row) for row in history])
    if "<!-- phase3-ledger:start -->" in existing:
        if any(existing.count(f"<!-- phase3-ledger:{boundary} -->") != 1 for boundary in ("start", "end")):
            raise ValueError("invalid Phase 3 block markers")
        updated = re.sub(r"<!-- phase3-ledger:start -->.*?<!-- phase3-ledger:end -->", lambda _: block, existing, flags=re.S)
    else:
        anchor = "## What the measurements support"
        if existing.count(anchor) != 1:
            raise ValueError("missing or duplicate Phase 3 insertion heading")
        updated = existing.replace(anchor, block + "\n\n" + anchor, 1)
    checkpoints.atomic_json(evidence / "paired.json", summaries)
    summary_text = phase_summary(summaries, checkpoints.read_json(evidence / "cleanup.json")["verified_at"])

    def write_ledger(output):
        writer = csv.DictWriter(output, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(history)
    atomic_text(LEDGER, write_ledger)
    atomic_text(RESULTS, lambda output: output.write(updated))
    atomic_text(SUMMARY, lambda output: output.write(summary_text))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--render", action="store_true", help="write Markdown from the public ledger to stdout")
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--phase1", type=Path)
    parser.add_argument("--phase2", type=Path)
    args = parser.parse_args()
    if args.render:
        print(render(read_ledger(LEDGER)[1]))
    elif all((args.evidence, args.phase1, args.phase2)):
        update(args.evidence, args.phase1, args.phase2)
    else:
        parser.error("supply --render or all three evidence directories")


if __name__ == "__main__":
    main()
