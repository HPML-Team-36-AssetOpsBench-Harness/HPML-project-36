# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8"]
# ///
"""Batch-to-batch noise in Val-13 results, and what it means for each comparison.

Unit of analysis: one Val-13 batch (its mean Closeness and its active minutes).
Batches with identical harness flags (values included) and serving settings form a
configuration. The tracked writer ABBA CSV adds its batches by writer.

- Configurations: n, mean, SD and range per configuration.
- Pooled SD (log minutes for time): within configuration (all repeats), and within block (repeats from the
  same session, run ID without its last "-<arm>" part). ABBA comparisons sit inside one
  block, so their noise is the within-block SD.
- Comparisons: difference of means for each published comparison, with a 95% interval
  from the within-block pooled SD. Batches are treated as independent; question
  pairing is not used here.
- Minimum detectable difference (alpha 0.05 two-sided, power 0.8) per batches per arm.

With private run folders, `--pair` adds a per-question paired bootstrap:

    python -m profiling.noise_analysis --pair CAND_DIR1,CAND_DIR2:REF_DIR1,REF_DIR2

Each folder is a harness run folder with summary.jsonl. Only aggregates are printed.
`--run-store DIR` runs the same bootstrap for every comparison whose batches all exist
as DIR/<run_id>/summary.jsonl, and writes docs/results/noise-paired.csv.

    python -m profiling.noise_analysis          # tables to docs/results, figure to docs/figures
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "serving" / "experiments" / "LEDGER.csv"
ABBA_CSV = ROOT / "docs" / "results" / "a6-c4-val-abba.csv"
RESULTS = ROOT / "docs" / "results"
FIGURES = ROOT / "docs" / "figures"

# metric -> (ledger column, divisor, analyse on log scale). Time noise grows with the
# mean (baseline ~80 min, phase caps ~30 min), so time is pooled as log minutes and
# reported as ratios.
METRICS = {"closeness": ("closeness", 1.0, False), "active_min": ("wall_clock_s", 60.0, True)}


def value(b: dict, m: str) -> float:
    return math.log(b[m]) if METRICS[m][2] else b[m]

# Tracked ABBA CSV rows have no flags. Their writer maps to a ledger configuration.
ABBA_WRITER_TO_RUN = {"A5": "remeasure-final-1", "A5+A6": "a6abba-a6-1"}

# (label, candidate runs, reference runs). Run IDs as cited in docs/FINAL_RESULTS.md
# and docs/HPML_EXPERIMENTS.md.
COMPARISONS = (
    ("Phase caps vs baseline (same VM)",
     ("remeasure-final-1", "remeasure-final-2"), ("remeasure-r0-1", "remeasure-r0-2")),
    ("Context budget vs baseline (same VM)",
     ("remeasure-a3-1", "remeasure-a3-2"), ("remeasure-r0-1", "remeasure-r0-2")),
    ("Uniform cap vs baseline (same VM)",
     ("remeasure-u-1", "remeasure-u-2"), ("remeasure-r0-1", "remeasure-r0-2")),
    ("MTP k=2 vs off (ABBA)",
     ("wave2b-20261203t01421796262168z-y279-b1", "wave2b-20261203t01421796262168z-y279-b2"),
     ("wave2b-20261203t01421796262168z-y279-a1", "wave2b-20261203t01421796262168z-y279-a2")),
    ("8/8 vs 4/4 clients/slots (ABBA)",
     ("wave2c-20261203t223943z-val-b1", "wave2c-20261203t223943z-val-b2"),
     ("wave2c-20261203t223943z-val-a1", "wave2c-20261203t223943z-val-a2")),
    ("6/6 vs 4/4, standard writer",
     ("wave3c-gpu-1206val-g5bb-val-b1", "wave3c-gpu-1206val-g5bb-val-b2"),
     ("wave3c-gpu-1206val-g5bb-val-a1", "wave3c-gpu-1206val-g5bb-val-a2")),
    ("6/6 vs 4/4, concise writer",
     ("wave3d-gpu-1206-wpo1-val-c1", "wave3d-gpu-1206-wpo1-val-c2"),
     ("wave3d-gpu-1206-wpo1-val-d1", "wave3d-gpu-1206-wpo1-val-d2")),
    ("Concise vs standard writer (Wave 3 ABBA)",
     ("l4-a6-abba-hatnem-val-b1", "l4-a6-abba-hatnem-val-b2"),
     ("l4-a6-abba-hatnem-val-a1", "l4-a6-abba-hatnem-val-a2")),
    ("Concise vs standard writer (A6 ABBA, g2-standard-16)",
     ("a6abba-a6-1", "a6abba-a6-2"), ("a6abba-final-1", "a6abba-final-2")),
    ("FP8 vs BF16 weights (FP8 ABBA)",
     ("fp8abba-fp8-1", "fp8abba-fp8-2"), ("fp8abba-final-1", "fp8abba-final-2")),
)


# --- Student t without SciPy ------------------------------------------------------

def t_cdf(x: float, df: float) -> float:
    """P(T <= x) by Simpson integration of the density from 0 to |x|."""
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    pdf = lambda u: c * (1 + u * u / df) ** (-(df + 1) / 2)  # noqa: E731
    a, n = abs(x), 2000
    h = a / n
    area = pdf(0) + pdf(a) + sum((4 if i % 2 else 2) * pdf(i * h) for i in range(1, n))
    half = area * h / 3
    return 0.5 + half if x >= 0 else 0.5 - half


def t_ppf(p: float, df: float) -> float:
    lo, hi = -200.0, 200.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_cdf(mid, df) < p else (lo, mid)
    return (lo + hi) / 2


def pooled_sd(groups: list[list[float]]) -> tuple[float, int]:
    """Pooled SD over groups with two or more values, and its degrees of freedom."""
    used = [g for g in groups if len(g) > 1]
    df = sum(len(g) - 1 for g in used)
    ss = sum(sum((v - mean(g)) ** 2 for v in g) for g in used)
    return math.sqrt(ss / df), df


def mdd(sd: float, df: int, n_per_arm: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Minimum detectable difference of two means with n batches per arm."""
    return (t_ppf(1 - alpha / 2, df) + t_ppf(power, df)) * sd * math.sqrt(2 / n_per_arm)


# --- Data -----------------------------------------------------------------------

def load_batches() -> dict[str, dict]:
    """run_id -> {config, block, vm, closeness, active_min} for every scored Val batch."""
    with LEDGER.open(newline="", encoding="utf-8") as f:
        ledger = [r for r in csv.DictReader(f) if r["split"].lower() == "val" and r["closeness"]]
    batches = {}
    for r in ledger:
        config = json.dumps([json.loads(r["harness_flags"]), r["serving_preset"], r["concurrency"],
                             r["max_num_seqs"], r["max_model_len"], r["mtp_steps"], r["prefix_cache"]])
        batches[r["run_id"]] = {"config": config, "vm": r["vm_machine_type"], "source": "ledger",
                                **{m: float(r[col]) / s for m, (col, s, _) in METRICS.items()}}
    with ABBA_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            batches[r["run_id"]] = {"config": batches[ABBA_WRITER_TO_RUN[r["writer"]]]["config"],
                                    "vm": "unrecorded", "source": ABBA_CSV.name,
                                    **{m: float(r[col]) / s for m, (col, s, _) in METRICS.items()}}
    for run_id, b in batches.items():
        b["block"] = run_id.rsplit("-", 1)[0]
    return batches


def config_names(batches: dict[str, dict]) -> dict[str, str]:
    """Readable name per configuration, from its flags and serving settings."""
    names = {}
    for b in batches.values():
        flags, preset, clients, slots, length, mtp, _ = json.loads(b["config"])
        writer = ("concise writer" if "--a6-concise-writer" in flags else
                  "phase caps" if "--a5-phase-caps" in flags else
                  "context budget" if "--a3-context-cap" in flags else
                  "uniform cap" if "12288" in flags else "baseline")
        names[b["config"]] = f"{writer}, {clients}/{slots}, {int(length) // 1024}K" + (
            f", MTP k={mtp}" if mtp != "0" else "") + (", FP8 weights" if "fp8" in preset else "")
    return names


# --- Analysis -------------------------------------------------------------------

def analyse(batches: dict[str, dict]) -> dict:
    names = config_names(batches)
    by_config, by_block = defaultdict(list), defaultdict(list)
    for run_id, b in batches.items():
        by_config[b["config"]].append(run_id)
        by_block[(b["config"], b["block"])].append(run_id)

    out = {"configs": [], "pooled": {}, "comparisons": [], "mdd": []}
    for config, ids in sorted(by_config.items(), key=lambda kv: -len(kv[1])):
        row = {"configuration": names[config], "batches": len(ids),
               "vm_types": len({batches[i]["vm"] for i in ids}), "run_ids": " ".join(ids)}
        for m in METRICS:
            v = [batches[i][m] for i in ids]
            row |= {f"{m}_mean": mean(v), f"{m}_sd": stdev(v) if len(v) > 1 else "",
                    f"{m}_min": min(v), f"{m}_max": max(v)}
        out["configs"].append(row)

    for m in METRICS:
        out["pooled"][m] = {
            "within_configuration": pooled_sd([[value(batches[i], m) for i in ids] for ids in by_config.values()]),
            "within_block": pooled_sd([[value(batches[i], m) for i in ids] for ids in by_block.values()]),
        }

    for label, cand, ref in COMPARISONS:
        row = {"comparison": label, "candidate_batches": len(cand), "reference_batches": len(ref)}
        for m in METRICS:
            sd, df = out["pooled"][m]["within_block"]
            diff = mean(value(batches[i], m) for i in cand) - mean(value(batches[i], m) for i in ref)
            half = t_ppf(0.975, df) * sd * math.sqrt(1 / len(cand) + 1 / len(ref))
            if METRICS[m][2]:
                row |= {f"{m}_ratio": math.exp(diff), f"{m}_ci_low": math.exp(diff - half),
                        f"{m}_ci_high": math.exp(diff + half), f"{m}_ci_excludes_1": abs(diff) > half}
            else:
                row |= {f"{m}_diff": diff, f"{m}_ci_low": diff - half, f"{m}_ci_high": diff + half,
                        f"{m}_ci_excludes_0": abs(diff) > half}
        out["comparisons"].append(row)

    for n in (2, 3, 4, 6, 8, 12):
        row = {"batches_per_arm": n}
        for m in METRICS:
            for kind in ("within_block", "within_configuration"):
                d = mdd(*out["pooled"][m][kind], n)
                row[f"{m}_mdd_{'ratio_' if METRICS[m][2] else ''}{kind}"] = math.exp(d) if METRICS[m][2] else d
        out["mdd"].append(row)
    return out


def paired_bootstrap(cand_dirs: list[Path], ref_dirs: list[Path], reps: int = 10_000,
                     seed: int = 0) -> dict:
    """Per-question paired bootstrap of mean Closeness (candidate minus reference)."""
    def per_question(dirs: list[Path]) -> dict[str, float]:
        scores = defaultdict(list)
        for d in dirs:
            for line in (d / "summary.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    scores[str(r["scenario_id"])].append(float(r["closeness"]))
        return {k: mean(v) for k, v in scores.items()}

    cand, ref = per_question(cand_dirs), per_question(ref_dirs)
    keys = sorted(cand.keys() & ref.keys())
    deltas = [cand[k] - ref[k] for k in keys]
    rng = random.Random(seed)
    boot = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(reps))
    return {"questions": len(keys), "mean_delta": mean(deltas),
            "ci_low": boot[int(0.025 * reps)], "ci_high": boot[int(0.975 * reps) - 1],
            "wins": sum(d > 1e-12 for d in deltas), "losses": sum(d < -1e-12 for d in deltas)}


def paired_table(store: Path) -> list[dict]:
    """Per-question paired bootstrap for each comparison with all its batches in the store."""
    rows = []
    for label, cand, ref in COMPARISONS:
        if all((store / r / "summary.jsonl").is_file() for r in (*cand, *ref)):
            rows.append({"comparison": label, "candidate_runs": " ".join(cand), "reference_runs": " ".join(ref),
                         **paired_bootstrap([store / r for r in cand], [store / r for r in ref])})
    return rows


# --- Output ---------------------------------------------------------------------

def write_csv(path: Path, rows: list[dict]) -> None:
    def fmt(v):
        return f"{v:.5f}" if isinstance(v, float) else v
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows({k: fmt(v) for k, v in r.items()} for r in rows)


def plot(out: dict, batches: dict[str, dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, rust, gray = "#275B9C", "#B14F28", "#657282"
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained",
                                      gridspec_kw={"width_ratios": [1, 1.1]})
    configs = [c for c in out["configs"] if c["batches"] > 1]
    for y, c in enumerate(configs):
        vals = [batches[i]["closeness"] for i in c["run_ids"].split()]
        left.scatter(vals, [y] * len(vals), s=22, facecolors="white", edgecolors=blue, zorder=3)
        left.plot([c["closeness_mean"]] * 2, [y - 0.3, y + 0.3], color=blue, linewidth=2)
    left.set_yticks(range(len(configs)), [f"{c['configuration']} (n={c['batches']})" for c in configs],
                    fontsize=8)
    left.invert_yaxis()
    left.set(xlabel="Batch mean Closeness (Val-13)", title="Repeats of the same configuration")
    left.grid(axis="x")

    sd, df = out["pooled"]["closeness"]["within_block"]
    band = mdd(sd, df, 2)
    right.axvspan(-band, band, color=gray, alpha=0.15)
    right.axvline(0, color=gray, linewidth=1)
    for y, c in enumerate(out["comparisons"]):
        color = rust if c["closeness_ci_excludes_0"] else blue
        right.errorbar(c["closeness_diff"], y, xerr=[[c["closeness_diff"] - c["closeness_ci_low"]],
                       [c["closeness_ci_high"] - c["closeness_diff"]]], fmt="o", color=color, capsize=3)
    right.set_yticks(range(len(out["comparisons"])), [c["comparison"] for c in out["comparisons"]],
                     fontsize=8)
    right.invert_yaxis()
    right.set_xlabel("Closeness difference, candidate − reference (95% CI)")
    right.set_title(f"Shaded: ±{band:.3f}, detectable with 2 vs 2 batches", loc="right")
    right.grid(axis="x")
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"noise_band.{ext}", dpi=220,
                    **({"metadata": {"CreationDate": None, "ModDate": None}} if ext == "pdf" else {}))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pair", help="CAND_DIR[,DIR...]:REF_DIR[,DIR...] for a per-question bootstrap")
    parser.add_argument("--run-store", type=Path, help="private folder of <run_id>/summary.jsonl")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    if args.pair:
        cand, ref = (list(map(Path, side.split(","))) for side in args.pair.split(":"))
        print(json.dumps(paired_bootstrap(cand, ref), indent=1))
        return
    if args.run_store:
        rows = paired_table(args.run_store)
        write_csv(RESULTS / "noise-paired.csv", rows)
        for r in rows:
            print(f"{r['comparison']:55} {r['mean_delta']:+.4f} ({r['ci_low']:+.4f}, {r['ci_high']:+.4f}) "
                  f"W/L {r['wins']}/{r['losses']} of {r['questions']}")
        return

    batches = load_batches()
    out = analyse(batches)
    write_csv(RESULTS / "noise-configurations.csv", out["configs"])
    write_csv(RESULTS / "noise-comparisons.csv", out["comparisons"])
    write_csv(RESULTS / "noise-mdd.csv", out["mdd"])
    for m, kinds in out["pooled"].items():
        for kind, (sd, df) in kinds.items():
            print(f"{m:11} pooled {'log ' if METRICS[m][2] else ''}SD {kind:21} {sd:.4f} (df={df})")
    if not args.no_plot:
        plot(out, batches)


if __name__ == "__main__":
    main()
