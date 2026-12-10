# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8"]
# ///
"""Build the publication figures from tracked aggregate evidence."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, StrMethodFormatter

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1] / "serving" / "experiments"
REPLAY = "wave2b-20261203t01421796262168z-y279-"
TEAL = "#007F78"
BLUE = "#275B9C"
RUST = "#B14F28"
GRAY = "#657282"

type Row = dict[str, str]

# Markers identify concurrency independently of color. Wave 2C is a separate
# historical comparison, even where its configuration matches a matrix cell.
R0_VAL = ("Label-once baseline", "X", GRAY, ("phase3-20261202t200304z-r0",))
A3_VAL = ("Context budget", "P", GRAY, ("phase3-20261202t200304z-r0-a3",))
A5_SIGNOFF_VAL = ("4/4 phase caps (selection)", "D", BLUE, (
    "wave2c-20261203t223943z-val-a1", "wave2c-20261203t223943z-val-a2",
))
A5_SCHEDULING_VAL = ("4/4 phase caps (scheduling)", "o", BLUE, (
    "wave3c-gpu-1206val-g5bb-val-a1", "wave3c-gpu-1206val-g5bb-val-a2",
))
A6_SCHEDULING_VAL = ("4/4 concise writer", "o", TEAL, (
    "wave3d-gpu-1206-wpo1-val-d1", "wave3d-gpu-1206-wpo1-val-d2",
))
VAL_ARMS = (
    R0_VAL, A3_VAL, A5_SIGNOFF_VAL,
    ("8/8 phase caps", "v", BLUE, (
        "wave2c-20261203t223943z-val-b1", "wave2c-20261203t223943z-val-b2",
    )),
    A5_SCHEDULING_VAL,
    ("6/6 phase caps", "s", BLUE, (
        "wave3c-gpu-1206val-g5bb-val-b1", "wave3c-gpu-1206val-g5bb-val-b2",
    )),
    A6_SCHEDULING_VAL,
    ("6/6 concise writer", "s", TEAL, (
        "wave3d-gpu-1206-wpo1-val-c1", "wave3d-gpu-1206-wpo1-val-c2",
    )),
)


def read_ledger() -> dict[str, Row]:
    with (EXPERIMENTS / "LEDGER.csv").open(newline="", encoding="utf-8") as source:
        rows = [row for row in csv.DictReader(source) if row["split"].lower() != "test"]
    return {row["run_id"]: row for row in rows}


def save(fig, name: str) -> None:
    fig.savefig(HERE / f"{name}.png", dpi=220, pil_kwargs={"optimize": True})
    fig.savefig(HERE / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def plot_val_ablation_path(ledger: dict[str, Row]) -> None:
    with (HERE.parent / "results" / "a6-c4-val-abba.csv").open(newline="", encoding="utf-8") as source:
        repeats = list(csv.DictReader(source))
    a5 = [ledger[run_id] for run_id in A5_SIGNOFF_VAL[3] + A5_SCHEDULING_VAL[3]]
    a6 = [ledger[run_id] for run_id in A6_SCHEDULING_VAL[3]]
    a5.extend(row for row in repeats if row["writer"] == "A5")
    a6.extend(row for row in repeats if row["writer"] == "A5+A6")
    stages = ([ledger[R0_VAL[3][0]]], [ledger[A3_VAL[3][0]]], a5, a6)
    names = ("Label-once\nbaseline", "+ Per-call\ncontext budget", "+ Phase caps\nand compaction", "+ Concise\nwriter")
    ticks = [f"{name}\n(n={len(rows)})" for name, rows in zip(names, stages)]

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.85), layout="constrained")
    for ax, field, scale, color, label, limits, precision in (
        (axes[0], "closeness", 1, TEAL, "Mean Closeness", (0.44, 0.70), 5),
        (axes[1], "wall_clock_s", 60, BLUE, "Active batch time (min)", (0, 125), 2),
    ):
        values = [[float(row[field]) / scale for row in batch] for batch in stages]
        averages = [mean(batch) for batch in values]
        ax.plot(range(4), averages, color=color, linestyle="--", marker="o",
                linewidth=1.8, markersize=5.5, zorder=5)
        for x, (value, batch) in enumerate(zip(averages, values)):
            if len(batch) > 1:
                positions = [x + 0.045 * (i - (len(batch) - 1) / 2) for i in range(len(batch))]
                ax.scatter(positions, batch, s=21, facecolors="white", edgecolors=color,
                           linewidths=0.95, zorder=4)
            ax.vlines(x, min(batch), max(batch), color=color, linewidth=4, alpha=0.24, zorder=2)
            label_text = f"{value:.{precision}f}"
            if len(batch) > 1:
                label_text = f"mean {label_text}"
            ax.annotate(label_text, (x, max(batch)), xytext=(5, 8),
                        textcoords="offset points", ha="center", color=color, weight="bold",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        ax.set(ylabel=label, xlim=(-0.28, 3.39), ylim=limits)
        ax.set_xticks(range(4), ticks, fontsize=8.5)
        ax.grid(axis="y")
    fig.suptitle("Val-13 · Batch means and observed ranges", fontsize=12, weight="bold")
    save(fig, "val_ablation_path")


def plot_val(ledger: dict[str, Row]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 4.5), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.98, bottom=0.33, top=0.91, wspace=0.13)
    # The baseline reference rate converts every batch to the same cost basis.
    reference_rate = float(ledger[VAL_ARMS[0][3][0]]["hourly_vm_usd"])
    points = []
    for label, marker, color, ids in VAL_ARMS:
        rows = [ledger[run_id] for run_id in ids]
        minutes = mean(float(row["wall_clock_s"]) / 60 for row in rows)
        cost = mean(
            float(row["wall_clock_s"]) * reference_rate / (3600 * int(row["n_items"]))
            for row in rows
        )
        quality = mean(float(row["closeness"]) for row in rows)
        points.append((minutes, cost, quality))
        for ax, x in zip(axes, (minutes, cost)):
            ax.scatter(x, quality, marker=marker, color=color, label=label,
                       s=55, edgecolors="white", linewidths=0.65, zorder=3)

    for i, ax in enumerate(axes):
        ordered = sorted(((p[i], p[2]) for p in points), key=lambda point: (point[0], -point[1]))
        frontier = []
        for x, y in ordered:
            if not frontier or y > frontier[-1][1]:
                frontier.append((x, y))
        ax.plot(*zip(*frontier), color=GRAY, linewidth=1, linestyle="--", zorder=1)
        ax.grid(axis="both")
        ax.set_ylim(0.488, 0.618)
    axes[0].set(title="Active batch time", xlabel="Minutes", ylabel="Val-13 mean Closeness")
    axes[1].set(title="Normalized active compute", xlabel="USD per scored question")
    axes[1].xaxis.set_major_formatter(FormatStrFormatter("$%.02f"))
    axes[1].text(0.98, 0.96, f"Reference rate ${reference_rate:.6f}/h",
                 transform=axes[1].transAxes, ha="right", va="top", fontsize=8, color=GRAY)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Clients / slots, and configuration",
               loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=3)
    save(fig, "val_pareto_frontier")


def plot_replay(ledger: dict[str, Row]) -> None:
    fig, (replay, val) = plt.subplots(1, 2, figsize=(8.8, 3.45), layout="constrained")
    # Plot every measured repeat for C4/S4. The S8 replay uses eight requests
    # and is a separate comparison at C8/S8.
    for group, suffixes in enumerate((
        ("t1a-k0-screen", "t1a-k2-screen", "t1a-k2-repeat", "t1a-k3-screen", "t1a-k3-repeat"),
        ("t1b-k0-c8", "t1b-k3-c8"),
    )):
        for k, offset, marker, color in ((0, -0.22, "o", GRAY), (2, 0, "s", BLUE), (3, 0.22, "^", TEAL)):
            rates = [float(ledger[REPLAY + suffix]["output_tokens_per_second"])
                     for suffix in suffixes if f"-k{k}-" in suffix]
            positions = [group + offset + 0.045 * i for i in range(len(rates))]
            replay.scatter(positions, rates, marker=marker, color=color,
                           label=f"k={k}" if group == 0 else None, s=42, zorder=3)
    replay.set(title="Fixed-length replay · 512 tokens", ylabel="Output tokens/s",
               xlim=(-0.45, 1.45), ylim=(30, 68))
    replay.annotate("5 peak running", xy=(1.22, float(
        ledger[REPLAY + "t1b-k3-c8"]["output_tokens_per_second"]
    )), xytext=(-7, 12), textcoords="offset points", ha="right", fontsize=8, color=TEAL)
    replay.set_xticks([0, 1], ["4 requests · 4 slots", "8 requests · 8 slots"])
    replay.grid(axis="y")
    replay.legend(loc="upper left", ncol=3)

    deltas = [float(ledger[REPLAY + suffix]["paired_delta_closeness"]) for suffix in ("b1", "b2")]
    val.barh([2, 1, 0], [*deltas, mean(deltas)], color=[RUST, RUST, "#79381F"], height=0.59)
    val.set(title="Full workflow · Val-13 with 4 clients / 4 slots",
            xlabel="Paired Closeness change (k=2 minus off)", xlim=(-0.16, 0.007))
    val.set_yticks([2, 1, 0], ["Pair 1", "Pair 2", "Mean"])
    val.axvline(0, color=GRAY, linewidth=0.8)
    val.grid(axis="x")
    for y, delta in zip([2, 1, 0], [*deltas, mean(deltas)]):
        val.text(delta - 0.003, y, f"{delta:+.5f}", ha="right", va="center", fontsize=8)
    save(fig, "replay_vs_e2e_gap")


def plot_tokens(ledger: dict[str, Row]) -> None:
    ids = ("phase2a-l4-pyjECc-r0", "phase2a-l4-pyjECc-a3",
           "wave2c-20261203t183514z-train-a5-restart", "wave3c-gpu-12041818-bbyk-train-a6")
    counts = [int(ledger[run_id]["client_out_tokens"]) for run_id in ids]
    anatomy = ledger["wave3b-20261204-train-c4-anatomy"]
    # The tracked Wave 3B report contains the per-field breakdown absent
    # from the ledger. Read its published aggregate table, never raw replies.
    report = (EXPERIMENTS / "WAVE3B.md").read_text(encoding="utf-8")
    tokens_by_phase = re.search(
        r"^\| Exploration / writer output tokens \|[^\n]+?\| ([\d,]+) / ([\d,]+) \|$",
        report, re.MULTILINE,
    )
    reasoning_field = re.search(r"writer `reasoning` ([\d,]+)", report)
    if tokens_by_phase is None or reasoning_field is None:
        raise ValueError("Writer token breakdown missing from WAVE3B.md")
    explore, writer = (int(count.replace(",", "")) for count in tokens_by_phase.groups())
    reasoning = int(reasoning_field[1].replace(",", ""))
    if explore + writer != int(anatomy["client_out_tokens"]) or not 0 < reasoning <= writer:
        raise ValueError("Wave 3B field counts disagree with the instrumented ledger row")
    fig, (train, fields) = plt.subplots(1, 2, figsize=(8.8, 3.6), layout="constrained",
                                       gridspec_kw={"width_ratios": [1.5, 1]})
    width = 0.72
    train.bar([0, 4], [counts[0], counts[-1]], color=[GRAY, TEAL], width=width, zorder=2)
    for x, (previous, current) in enumerate(zip(counts, counts[1:]), start=1):
        train.bar(x, previous - current, bottom=current, width=width, color=BLUE, zorder=2)
        train.text(x, (previous + current) / 2, f"−{previous - current:,}",
                   ha="center", va="center", color="white", fontsize=7.5)
    for x, count in enumerate(counts):
        train.hlines(count, x + width / 2, x + 1 - width / 2, color=GRAY, lw=0.9)
    for x, count in ((0, counts[0]), (4, counts[-1])):
        train.text(x, count + 8500, f"{count:,}", ha="center", fontsize=8)
    train.set_xticks(range(5), ["Label-once\nbaseline", "+ Context\nbudget",
                               "+ Phase caps\nand compaction", "+ Concise\nwriter", "Final"], fontsize=8)
    train.set(title="Train-32 · cumulative output budgets", ylabel="Client output tokens",
              ylim=(0, 380000))
    train.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    train.grid(axis="y")

    fields.barh([1, 0], [reasoning, explore], color=[RUST, BLUE], height=0.48)
    fields.barh(1, writer - reasoning, left=reasoning, color=GRAY, height=0.48)
    fields.text(reasoning / 2, 1, f"{reasoning / writer:.1%}\nreasoning",
                ha="center", va="center", color="white", fontsize=9, weight="bold")
    fields.text(explore / 2, 0, f"{explore:,}", ha="center", va="center", color="white", fontsize=9)
    fields.set_yticks([1, 0], ["Writer", "Explore"])
    fields.set(title=f"Phase-caps batch · {writer / (writer + explore):.1%} writer", xlabel="Client output tokens", xlim=(0, 110000))
    fields.set_xticks([0, 50000, 100000], ["0", "50,000", "100,000"])
    fields.grid(axis="x")
    save(fig, "token_waterfall")


MATCHED_ARMS = (
    ("Label-once baseline", "X", GRAY, "remeasure-r0-"),
    ("Uniform 12,288-token cap", "s", RUST, "remeasure-u-"),
    ("Context budget", "P", BLUE, "remeasure-a3-"),
    ("Phase caps and compaction", "D", TEAL, "remeasure-final-"),
)


def plot_matched_remeasure(ledger: dict[str, Row]) -> None:
    """Same-VM matched re-measurement: two batches per configuration on one L4."""
    fig, ax = plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    for label, marker, color, prefix in MATCHED_ARMS:
        rows = [ledger[f"{prefix}{i}"] for i in (1, 2)]
        minutes = [float(row["wall_clock_s"]) / 60 for row in rows]
        quality = [float(row["closeness"]) for row in rows]
        ax.plot(minutes, quality, color=color, linewidth=1, alpha=0.5, zorder=1)
        ax.scatter(minutes, quality, marker=marker, facecolors="none", edgecolors=color, s=45, zorder=2)
        ax.scatter(mean(minutes), mean(quality), marker=marker, color=color, s=70,
                   edgecolors="white", linewidths=0.65, zorder=3, label=label)
    ax.set(xlabel="Active batch minutes", ylabel="Val-13 Closeness",
           title="Matched re-measurement on one L4 (g2-standard-8)")
    ax.grid(axis="both")
    fig.legend(*ax.get_legend_handles_labels(), title="Open: individual batches · filled: mean of two",
               loc="outside lower center", ncol=2)
    save(fig, "matched_remeasure")


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "axes.edgecolor": "#A4AEB4", "grid.color": "#DCE2E5", "grid.linewidth": 0.65,
        "legend.frameon": False, "legend.fontsize": 8.5, "pdf.fonttype": 42,
        "text.parse_math": False,
    })
    ledger = read_ledger()
    plot_val_ablation_path(ledger)
    plot_val(ledger)
    plot_replay(ledger)
    plot_tokens(ledger)
    plot_matched_remeasure(ledger)


if __name__ == "__main__":
    main()
