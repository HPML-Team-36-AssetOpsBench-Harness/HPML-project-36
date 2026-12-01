"""Summarize the final serving study: one CSV row per run (for W&B) and the Markdown tables in serving/FINAL.md.

    uv run python -m profiling.final_summary --csv serving/final-metrics.csv

Arms (10 training questions, one fresh server per run):
  A  BF16, no prefix cache, 1 client. Run once, in two parts: a Spot preemption stopped the first part after 7
     questions (`fr-A-base-c1-r1`, scores rebuilt from the saved answers into summary_partial.jsonl, server
     metrics lost); the other 3 questions ran as `fr-A-base-c1-r1b`. With one client the questions run one
     after another, so the batch time is the sum of the question times.
  B  FP8 + prefix cache + MTP with 2 draft tokens, 4 clients.
  C  BF16 + prefix cache, 4 clients.
  D  B plus the repetition stop (VLLM_REPETITION_STOP=8-512:6), 4 clients.
  E  D with 8 clients.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
from statistics import fmean

from profiling.serving_bench import read_json, report_row, run_path

SPOT_USD_PER_HOUR = 0.4741  # g2-standard-8 with one L4, us-east4, Spot (the rate the pilot used)
A_PARTS = ("fr-A-base-c1-r1", "fr-A-base-c1-r1b")
ARMS = {
    "A": ("BF16, no prefix cache, 1 client", None),
    "B": ("FP8 + prefix + MTP2, 4 clients", "fr-B-fp8mtp2-c4-r{}"),
    "C": ("BF16 + prefix, 4 clients", "fr-C-prefix-c4-r{}"),
    "D": ("B + repetition stop, 4 clients", "fr-D-repstop-c4-r{}"),
    "E": ("B + repetition stop, 8 clients", "fr-E-repstop-c8-r{}"),
}
CSV_COLUMNS = [  # scalar metrics only; report_row also returns provenance fields
    "Arm", "Repeat", "Repetition stop", "Run", "Preset", "Cache", "Clients", "N", "Errors", "Batch s", "TPOT mean s",
    "Questions/min", "Closeness", "Exact", "Est. compute USD/q", "Speedup vs A", "Question p50 s", "Question p90 s",
    "TTFT p50 s", "TTFT p90 s", "TPOT p90 s", "ITL mean s", "Queue mean s", "Queue p50 s", "Queue p90 s",
    "Prefill mean s", "Decode mean s", "Input tok/q", "Output tok/q", "Output tok/s", "Total tok/s",
    "Server output tok/s", "Server requests", "Server preemptions", "Attempted questions/min", "GPU peak MiB",
    "Prefix hit rate", "MTP acceptance", "Actual USD", "Actual USD/q", "Abandoned output tok",
]
PAIRS = (("A", "B"), ("C", "B"), ("A", "C"), ("B", "D"), ("D", "E"), ("A", "D"), ("A", "E"))


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def baseline_row() -> tuple[dict, dict] | None:
    """Arm A from its two parts. Token counts and server metrics cover the second part only."""
    part, rest = run_path(A_PARTS[0]) / "summary_partial.jsonl", run_path(A_PARTS[1]) / "summary.jsonl"
    if not (part.is_file() and rest.is_file()):
        return None
    rows = _records(part) + _records(rest)
    seconds = sum(r["seconds"] for r in rows)
    server = read_json(run_path(A_PARTS[1]) / "vllm_metrics.json")
    meta = read_json(run_path(A_PARTS[1]) / "serving_run.json")
    n = len(rows)
    result = {
        "Run": "+".join(A_PARTS), "Preset": meta["preset"], "Cache": meta["cache_state"], "Clients": meta["threads"],
        "N": n, "Errors": sum(bool(r.get("error")) for r in rows), "Batch s": seconds,
        "TPOT mean s": (server.get("tpot_s") or {}).get("mean"), "Questions/min": n * 60 / seconds,
        "Closeness": fmean(r["closeness"] for r in rows), "Exact": f"{sum(r['strict'] for r in rows)}/{n}",
        "Est. compute USD/q": seconds * SPOT_USD_PER_HOUR / (3600 * n),
    }
    return result, {str(r["scenario_id"]): r for r in rows}


def collect() -> dict[str, list[tuple[dict, dict]]]:
    """arm -> [(csv row, {question id: summary record})] for every finished run."""
    arms: dict[str, list] = {arm: [] for arm in ARMS}
    if base := baseline_row():
        arms["A"].append(base)
    for arm, (_, pattern) in ARMS.items():
        for k in (1, 2, 3) if pattern else ():
            name = pattern.format(k)
            if not (run_path(name) / "summary.jsonl").is_file():
                continue
            result, scores, _ = report_row(name, SPOT_USD_PER_HOUR, None)
            meta = read_json(run_path(name) / "serving_run.json")
            server = read_json(run_path(name) / "vllm_metrics.json")
            client_tokens = result["Output tok/q"] * result["N"]
            # Tokens the server generated for requests the client gave up on (10-minute request timeout).
            result["Abandoned output tok"] = server["generation_tokens"] - client_tokens
            result["Repetition stop"] = meta.get("repetition_stop") or ""
            arms[arm].append((result | {"Repeat": k}, {sid: r for (sid, _), r in scores.items()}))
    for arm, runs in arms.items():
        for result, _ in runs:
            result["Arm"] = arm
            if arms["A"]:
                result["Speedup vs A"] = arms["A"][0][0]["Batch s"] / result["Batch s"]
    return arms


def paired(runs_a: list, runs_b: list, reps: int = 20000) -> tuple[float, float]:
    """Mean closeness difference b - a over questions (each question averaged over repeats) and a
    two-sided sign-flip p-value."""
    def per_question(runs):
        return {q: fmean(scores[q]["closeness"] for _, scores in runs) for q in runs[0][1]}
    qa, qb = per_question(runs_a), per_question(runs_b)
    diffs = [qb[q] - qa[q] for q in qa]
    observed = abs(fmean(diffs))
    rng = random.Random(0)
    hits = sum(abs(fmean(d * rng.choice((1, -1)) for d in diffs)) >= observed - 1e-12 for _ in range(reps))
    return fmean(diffs), hits / reps


def _span(values: list[float], fmt: str) -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    if len(values) == 1:
        return format(values[0], fmt)
    return f"{format(fmean(values), fmt)} ({format(min(values), fmt)} to {format(max(values), fmt)})"


def markdown(arms: dict[str, list]) -> str:
    lines = ["| Arm | Runs | Batch time, s | Questions/min | Speedup vs A | Output tokens | Abandoned tokens | "
             "TPOT, ms | Closeness | Exact | USD/question (Spot) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, runs in arms.items():
        if not runs:
            continue
        col = lambda key, scale=1.0: [r[key] * scale if r.get(key) is not None else None for r, _ in runs]  # noqa: E731
        tokens = [r["Output tok/q"] * r["N"] if r.get("Output tok/q") is not None else None for r, _ in runs]
        speed = "n/a"
        if arms["A"]:  # ratio of mean batch times; the range comes from the single runs
            base, batch = arms["A"][0][0]["Batch s"], col("Batch s")
            speed = f"{base / fmean(batch):.2f}x"
            if len(batch) > 1:
                speed += f" ({base / max(batch):.2f} to {base / min(batch):.2f})"
        lines.append(
            f"| {arm}: {ARMS[arm][0]} | {len(runs)} | {_span(col('Batch s'), ',.0f')} | "
            f"{_span(col('Questions/min'), '.2f')} | {speed} | {_span(tokens, ',.0f')} | "
            f"{_span(col('Abandoned output tok'), ',.0f')} | {_span(col('TPOT mean s', 1000), '.1f')} | "
            f"{_span(col('Closeness'), '.3f')} | {', '.join(r['Exact'] for r, _ in runs)} | "
            f"{_span(col('Est. compute USD/q'), '.4f')} |")
    lines += ["", "| Comparison | Speedup (mean batch time) | Closeness difference | Sign-flip p |", "|---|---|---|---|"]
    for a, b in PAIRS:
        if arms[a] and arms[b]:
            diff, p = paired(arms[a], arms[b])
            speed = fmean(r["Batch s"] for r, _ in arms[a]) / fmean(r["Batch s"] for r, _ in arms[b])
            lines.append(f"| {b} against {a} | {speed:.2f}x | {diff:+.3f} | {p:.2f} |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", type=Path, help="write one row per run here (read by profiling.wandb_sync)")
    args = parser.parse_args()
    arms = collect()
    print(markdown(arms))
    if args.csv:
        rows = [result for runs in arms.values() for result, _ in runs]
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nwrote {len(rows)} rows to {args.csv}")


if __name__ == "__main__":
    main()
