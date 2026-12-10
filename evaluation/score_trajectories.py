"""Score agent trajectories saved by the AssetOpsBench fork (e.g. stirrup + knowledge).

The fork's scenario_suite_runner writes one JSON per scenario to its trajectory folder
(AGENT_TRAJECTORY_DIR): {"scenario_id", "answer", "trajectory": {"turns": [...]}, ...}.
This scores each answer with the same official scorer and closeness definition as
harness/run.py, and writes HARNESS_OUT_DIR/<name>/summary.jsonl and REPORT.md, so the
results line up with label-once and direct runs.

    uv run python -m evaluation.score_trajectories --name stirrup-tags-qwen \
        --runs DIR_REP0 DIR_REP1

Each --runs folder (searched recursively) is one repetition. Test scenarios stay sealed (load_scenario refuses them).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common.paths import out_dir
from evaluation.aob_scorer import official_scores
from evaluation.scenario import load_scenario
from evaluation.score import summarize


def _turns(record: dict) -> list[dict]:
    trajectory = record.get("trajectory")
    return (trajectory.get("turns") or []) if isinstance(trajectory, dict) else []


def tokens(record: dict) -> tuple[int, int, int]:
    turns = _turns(record)
    calls = sum(len(t.get("tool_calls") or []) for t in turns)
    return (sum(t.get("input_tokens") or 0 for t in turns), sum(t.get("output_tokens") or 0 for t in turns), calls)


def load_runs(folders: list[Path], ids: set[str] | None = None) -> list[dict]:
    records = []
    for rep, folder in enumerate(folders):
        files = sorted(folder.rglob("*.json"))
        if not files:
            raise SystemExit(f"no trajectory files in {folder}")
        for f in files:
            raw = json.loads(f.read_text(encoding="utf-8"))
            sid = str(raw.get("scenario_id") or "")
            if not sid or (ids is not None and sid not in ids):
                continue
            tin, tout, calls = tokens(raw)
            records.append({"scenario_id": sid, "rep": rep, "answer": str(raw.get("answer") or ""),
                            "input_tokens": tin, "output_tokens": tout, "tool_calls": calls,
                            "turns": len(_turns(raw)),
                            "model": raw.get("model"), "runner": raw.get("runner")})
    return records


def report(name: str, records: list[dict], reps: int) -> str:
    by_sid: dict[str, list[dict]] = {}
    for r in records:
        by_sid.setdefault(r["scenario_id"], []).append(r)
    models = sorted({str(r["model"]) for r in records})
    lines = [f"# {name}", "", f"Runner: {', '.join(sorted({str(r['runner']) for r in records}))}; "
             f"model: {', '.join(models)}; {reps} run(s) per scenario.", "",
             "| Scenario | Closeness (mean) | Per run | Strict (runs) | Within 1 | Tokens in/out (mean) |",
             "|---|---|---|---|---|---|"]
    for sid, rs in sorted(by_sid.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else kv[0]):
        lines.append(f"| {sid} | {sum(r['closeness'] for r in rs) / len(rs):.3f} | "
                     f"{', '.join(f'{r['closeness']:.2f}' for r in rs)} | {sum(r['strict'] for r in rs)}/{len(rs)} | "
                     f"{sum(r['within_1'] for r in rs) / len(rs):.2f} | "
                     f"{sum(r['input_tokens'] for r in rs) // len(rs)}/{sum(r['output_tokens'] for r in rs) // len(rs)} |")
    mean = sum(sum(r["closeness"] for r in rs) / len(rs) for rs in by_sid.values()) / len(by_sid)
    per_rep = [sum(r["closeness"] for r in records if r["rep"] == k) / max(1, sum(r["rep"] == k for r in records))
               for k in range(reps)]
    lines += ["", f"Mean closeness: {mean:.3f} over {len(by_sid)} scenarios "
              f"(per run: {', '.join(f'{m:.3f}' for m in per_rep)}).",
              f"Strict passes per run (mean): {sum(r['strict'] for r in records) / reps:.1f}.",
              f"Tokens: {sum(r['input_tokens'] for r in records)} in / {sum(r['output_tokens'] for r in records)} out."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True, help="output folder under HARNESS_OUT_DIR")
    p.add_argument("--runs", nargs="+", type=Path, required=True, help="trajectory folders, one per repetition")
    p.add_argument("--ids", help="comma-separated scenario ids to keep (default: all found)")
    args = p.parse_args(argv)
    records = load_runs(args.runs, set(args.ids.split(",")) if args.ids else None)
    if not records:
        raise SystemExit("no matching trajectories")
    golds = [load_scenario(r["scenario_id"], with_answer=True).ground_truth for r in records]
    for r, official in zip(records, official_scores([(g, r["answer"]) for g, r in zip(golds, records)])):
        s = summarize(official)
        r |= {k: s[k] for k in ("strict", "closeness", "within_1")} | {"keys": s["keys"]}
    run_dir = out_dir() / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "summary.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    text = report(args.name, records, len(args.runs))
    (run_dir / "REPORT.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
