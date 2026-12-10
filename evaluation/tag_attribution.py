"""Split the error of a frozen run into tag error and question-understanding error.

Compares two harness runs that differ only in `--tags-file`: one on the frozen predicted
tags, one on oracle tags (evaluation/oracle_tags.py). Reads each run's summary.jsonl and
prints scores only.

  P = closeness with predicted tags, O = closeness with oracle tags (per-scenario means
  over repeats, averaged over the scenarios both runs scored)
  tag error         O - P
  remaining error   1 - O   (question reading, counting code, answer-key noise)
  tag share         (O - P) / (1 - P)

    uv run python -m evaluation.tag_attribution --predicted <run> --oracle <run> [--per-scenario]
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def load_run(path: Path) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = defaultdict(list)
    for line in (path / "summary.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[str(r["scenario_id"])].append(r)
    return rows


def _mean(xs) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def per_scenario(run: dict[str, list[dict]]) -> dict[str, dict]:
    return {sid: {"closeness": _mean(r["closeness"] for r in rs),
                  "strict": _mean(float(bool(r.get("strict"))) for r in rs),
                  "errors": sum(1 for r in rs if r.get("error")), "runs": len(rs)}
            for sid, rs in run.items()}


def bootstrap_ci(diffs: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(_mean(rng.choice(diffs) for _ in diffs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def attribute(pred: dict[str, dict], oracle: dict[str, dict]) -> dict:
    sids = sorted(set(pred) & set(oracle), key=lambda s: (len(s), s))
    if not sids:
        raise ValueError("the two runs share no scenario")
    p = _mean(pred[s]["closeness"] for s in sids)
    o = _mean(oracle[s]["closeness"] for s in sids)
    diffs = [oracle[s]["closeness"] - pred[s]["closeness"] for s in sids]
    lo, hi = bootstrap_ci(diffs) if len(diffs) > 1 else (diffs[0], diffs[0])
    return {
        "scenarios": sids, "predicted": p, "oracle": o, "tag_error": o - p, "remaining_error": 1 - o,
        "tag_share": (o - p) / (1 - p) if p < 1 else float("nan"), "tag_error_ci95": (lo, hi),
        "better": sum(d > 1e-9 for d in diffs), "worse": sum(d < -1e-9 for d in diffs),
        "same": sum(abs(d) <= 1e-9 for d in diffs),
        "strict_predicted": _mean(pred[s]["strict"] for s in sids),
        "strict_oracle": _mean(oracle[s]["strict"] for s in sids),
        "errors_predicted": sum(pred[s]["errors"] for s in sids),
        "errors_oracle": sum(oracle[s]["errors"] for s in sids),
        "only_one_run": sorted(set(pred) ^ set(oracle)),
    }


def report(a: dict, pred: dict, oracle: dict, per_scenario_rows: bool = False) -> str:
    lo, hi = a["tag_error_ci95"]
    lines = [
        f"Paired scenarios: {len(a['scenarios'])}"
        + (f" (scored by one run only: {', '.join(a['only_one_run'])})" if a["only_one_run"] else ""),
        "",
        "| Measure | Value |",
        "| --- | ---: |",
        f"| Closeness, predicted tags (P) | {a['predicted']:.4f} |",
        f"| Closeness, oracle tags (O) | {a['oracle']:.4f} |",
        f"| Tag error, O - P (95% bootstrap CI) | {a['tag_error']:+.4f} ({lo:+.4f} to {hi:+.4f}) |",
        f"| Remaining error with oracle tags, 1 - O | {a['remaining_error']:.4f} |",
        f"| Share of the error that comes from tags, (O - P) / (1 - P) | {a['tag_share']:.1%} |",
        f"| Exact, predicted / oracle | {a['strict_predicted']:.3f} / {a['strict_oracle']:.3f} |",
        f"| Terminal errors, predicted / oracle | {a['errors_predicted']} / {a['errors_oracle']} |",
        f"| Scenarios better / worse / same with oracle tags | {a['better']} / {a['worse']} / {a['same']} |",
    ]
    if per_scenario_rows:
        lines += ["", "| Scenario | P | O | O - P |", "| --- | ---: | ---: | ---: |"]
        for s in a["scenarios"]:
            pc, oc = pred[s]["closeness"], oracle[s]["closeness"]
            lines.append(f"| {s} | {pc:.3f} | {oc:.3f} | {oc - pc:+.3f} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predicted", required=True, help="run folder (or name under HARNESS_OUT_DIR), frozen tags")
    p.add_argument("--oracle", required=True, help="run folder (or name under HARNESS_OUT_DIR), oracle tags")
    p.add_argument("--per-scenario", action="store_true", help="also print per-scenario scores (IDs and numbers)")
    a = p.parse_args(argv)

    def resolve(name: str) -> Path:
        path = Path(name).expanduser()
        if not path.exists():
            from common.paths import out_dir
            path = out_dir() / name
        return path

    pred, oracle = per_scenario(load_run(resolve(a.predicted))), per_scenario(load_run(resolve(a.oracle)))
    print(report(attribute(pred, oracle), pred, oracle, a.per_scenario))


if __name__ == "__main__":
    main()
