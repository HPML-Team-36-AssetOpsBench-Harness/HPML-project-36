"""FailureSensorIQ data with the cross-asset split from the GEPA/FailureSensorIQ paper (Table 1).

Run `uv run python -m fsiq.data` to write data/{train,val,test}.jsonl.
"""

from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset

DATASET = "ibm-research/FailureSensorIQ"
CONFIG = "single_true_multi_choice_qa"
REVISION = "5f9a736201916597345285bb6e712e3b8f4f0cfe"  # pinned so the splits never drift

# Splits are disjoint asset types, so the test score measures transfer to unseen assets.
SPLIT_ASSETS = {
    "train": ["electric motor", "steam turbine"],
    "val": ["aero gas turbine", "pump", "reciprocating internal combustion engine", "fan"],
    "test": ["industrial gas turbine", "compressor", "electric generator", "power transformer"],
}
EXPECTED_SIZES = {"train": 405, "val": 1024, "test": 1238}

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _to_example(row: dict) -> dict:
    # Same option format as the authors' notebook, so prompts match theirs exactly.
    options = "\n".join(f"  {i}) {o}" for i, o in zip(row["option_ids"], row["options"]))
    answer = row["option_ids"][row["correct"].index(True)]
    return {
        "id": row["id"],
        "asset": row["asset_name"],
        "question": row["question"],
        "options": options,
        "answer": answer,
    }


def load_splits() -> dict[str, list[dict]]:
    ds = load_dataset(DATASET, CONFIG, split="train", revision=REVISION)
    asset_to_split = {a: s for s, assets in SPLIT_ASSETS.items() for a in assets}
    splits: dict[str, list[dict]] = {s: [] for s in SPLIT_ASSETS}
    for row in ds:
        splits[asset_to_split[row["asset_name"]]].append(_to_example(row))
    for name, rows in splits.items():
        if len(rows) != EXPECTED_SIZES[name]:
            raise ValueError(f"{name}: expected {EXPECTED_SIZES[name]} rows, got {len(rows)}")
    return splits


def read_split(name: str) -> list[dict]:
    with (DATA_DIR / f"{name}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def to_gepa(example: dict) -> dict:
    """Convert an example to the gepa DefaultAdapter's DataInst shape."""
    return {
        "input": f"{example['question']}\n\n{example['options']}",
        "additional_context": {},
        "answer": example["answer"],
    }


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    for name, rows in load_splits().items():
        path = DATA_DIR / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(f"{name}: {len(rows)} -> data/{path.name}")


if __name__ == "__main__":
    main()
