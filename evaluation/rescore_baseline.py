"""Re-score the mentor's stirrup baseline (scenarios 1-65) with strict / closeness / within_1.

Uses the per-key comparison already stored with each run, so nothing is rerun and no
model is called. Writes HARNESS_OUT_DIR/baseline/baseline_scores.jsonl.

    uv run python -m evaluation.rescore_baseline
"""

from __future__ import annotations

import collections
import json

from common.paths import baseline_aggregate, out_dir
from evaluation.score import summarize


def load_baseline_runs() -> list[dict]:
    results = json.loads(baseline_aggregate().read_text(encoding="utf-8"))["results"]
    runs = [r for r in results if str(r["scenario_id"]).isdigit() and 1 <= int(r["scenario_id"]) <= 65]
    runners = {r.get("runner") for r in runs}
    if runners != {"stirrup-agent"}:
        raise ValueError(f"expected only stirrup-agent runs, got {runners}")
    return runs


def model_name(model_id: str) -> str:
    """'litellm_proxy/aws/claude-opus-5' -> 'claude-opus-5'."""
    return model_id.rsplit("/", 1)[-1]


def main() -> None:
    rows = []
    for r in load_baseline_runs():
        s = summarize(r["score"]["details"])
        s['strict'] = bool(r['score']['passed'])
        rows.append({
            "scenario_id": str(r["scenario_id"]),
            "model": model_name(r["model"]),
            "answer": r.get("answer"),
            "strict": s["strict"],
            "closeness": s["closeness"],
            "within_1": s["within_1"],
        })
    dest = out_dir() / "baseline"
    dest.mkdir(exist_ok=True)
    with (dest / "baseline_scores.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    by_model = collections.defaultdict(list)
    for row in rows:
        by_model[row["model"]].append(row)
    n = len(rows)
    print(f"runs: {n}  strict: {sum(r['strict'] for r in rows)}  "
          f"closeness: {sum(r['closeness'] for r in rows) / n:.3f}  "
          f"within_1: {sum(r['within_1'] for r in rows) / n:.3f}")
    print(f"{'model':<22} {'runs':>4} {'strict':>6} {'closeness':>9} {'within_1':>8}")
    for m, rs in sorted(by_model.items(), key=lambda kv: -sum(r["closeness"] for r in kv[1]) / len(kv[1])):
        k = len(rs)
        print(f"{m:<22} {k:>4} {sum(r['strict'] for r in rs):>6} "
              f"{sum(r['closeness'] for r in rs) / k:>9.3f} {sum(r['within_1'] for r in rs) / k:>8.3f}")
    print(f"\nwrote {dest / 'baseline_scores.jsonl'}")


if __name__ == "__main__":
    main()
