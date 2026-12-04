"""Regenerate the Wave 2 section of serving/RESULTS.md from the public ledger."""

import csv
import json
from pathlib import Path
from statistics import mean

from common.paths import REPO_ROOT

START = "<!-- wave2-ledger:start -->"
END = "<!-- wave2-ledger:end -->"


def render(ledger: Path) -> str:
    with ledger.open(newline="", encoding="utf-8") as handle:
        rows = {row["step_name"]: row for row in csv.DictReader(handle)}

    def values(steps: tuple[str, ...], field: str) -> list[float]:
        return [float(rows[step][field]) for step in steps]

    replay_k3, replay_c8 = values(("t1a-k3-repeat", "t1b-k0-c8"), "output_tokens_per_second")
    mtp_delta = mean(values(("wave2b-b1", "wave2b-b2"), "paired_delta_closeness"))
    train_delta = float(rows["wave2c-train-a5"]["paired_delta_closeness"])
    train_before, train_after = values(("wave2c-train-a3", "wave2c-train-a5"), "client_out_tokens")
    train_drop = 1 - train_after / train_before

    batches = ("wave2c-val-a1", "wave2c-val-b1", "wave2c-val-b2", "wave2c-val-a2")
    c4, c8 = (batches[0], batches[3]), (batches[1], batches[2])
    quality4, quality8 = (mean(values(group, "closeness")) for group in (c4, c8))
    minutes4, minutes8 = (mean(values(group, "wall_clock_s")) / 60 for group in (c4, c8))

    lines = [
        START, "",
        "## Wave 2B · 32K BF16 serving", "",
        f"- Track 1A reached **{replay_k3:.2f} output tok/s** at k=3 on the four-request C4/S4 repeat.",
        f"- Track 1B reached **{replay_c8:.2f} output tok/s** at MTP off and C8/S8 on the eight-request replay, "
        "with eight running requests and zero KV preemptions.",
        f"- On Val-13 at C4/S4, the mean paired Closeness change for k=2 minus MTP off was **{mtp_delta:+.5f}**. "
        "Both pairs favored MTP off. [Wave 2B protocol and results](experiments/WAVE2B.md)", "",
        "## Wave 2C · A5 and BF16 concurrency", "",
        f"On Train-32 at C4/S4, adding A5 to R0 + A3 changed paired Closeness by **{train_delta:+.3f}** "
        f"and reduced client output tokens by **{train_drop:.1%}**.", "",
        "| Val batch | Closeness | Exact | KV preemptions | Peak running | Client out | Engine out | "
        "Length finishes | A5 compactions | Active min |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, step in zip(("C4_1", "C8_1", "C8_2", "C4_2"), batches):
        row = rows[step]
        length = json.loads(row["finish_reasons"]).get("length", 0)
        compactions = sum(json.loads(row["a5_compaction_count"]).values())
        lines.append(
            f"| {name} | {float(row['closeness']):.5f} | {row['exact_match']} | "
            f"{float(row['kv_preemptions']):.0f} | {row['peak_running']} | "
            f"{int(row['client_out_tokens']):,} | {float(row['engine_out_tokens']):,.0f} | "
            f"{length} | {compactions} | {float(row['wall_clock_s']) / 60:.2f} |"
        )
    lines += [
        "",
        f"Across two repeats, **C4/S4 scored {quality4:.5f} in {minutes4:.2f} active min**, "
        f"and **C8/S8 scored {quality8:.5f} in {minutes8:.2f} active min**.",
        f"Both C8/S8 batches reached eight running requests and recorded KV preemptions. "
        f"The {quality8 - quality4:+.5f} Closeness difference coincided with those preemptions. "
        "This comparison cannot establish their contribution to the score difference.",
        "Client and engine output totals agreed in all four batches.", "",
        "**Test sign-off configuration** is R0 + A3 + A5 at 32K BF16, MTP and prefix caching off, "
        "C4/S4. C8/S8 is the faster measured Pareto point. The final serving Test sign-off is pending. "
        "[Wave 2C protocol and results](experiments/WAVE2C.md) · [Experiment ledger](experiments/LEDGER.csv)", "",
        END,
    ]
    return "\n".join(lines)


def main() -> None:
    path = REPO_ROOT / "serving" / "RESULTS.md"
    report = path.read_text(encoding="utf-8")
    block = render(path.parent / "experiments" / "LEDGER.csv")
    if START in report:
        before, _, rest = report.partition(START)
        _, marker, after = rest.partition(END)
        if not marker:
            raise ValueError("Missing Wave 2 end marker")
        report = before + block + after
    else:
        anchor = "<!-- phase3-ledger:end -->"
        if anchor not in report:
            raise ValueError("Missing Phase 3 end marker")
        report = report.replace(anchor, anchor + "\n\n" + block, 1)
    path.write_text(report, encoding="utf-8")


if __name__ == "__main__":
    main()
