"""Freeze the train / validation / test split of scenarios 1-65 (no 62).

Uses scenario IDs only; reads no scenario content.

- Near-duplicate questions are grouped and never split across partitions.
- Scenarios already used as worked examples during diagnosis are forced into train,
  together with their group mates.
- The rest is shuffled with a fixed seed and filled into test (19), then validation
  (13), then train.

    uv run python -m splits.make_splits
"""

from __future__ import annotations

import json
import random
from pathlib import Path

SEED = 0
IDS = [i for i in range(1, 66) if i != 62]
# Questions that are near-duplicates of each other (same answer, reworded).
GROUPS = [[1, 49], [2, 47], [12, 14], [30, 33, 35], [34, 42], [48, 51]]
# Used as worked examples in the failure analysis, so they cannot be held out.
FORCED_TRAIN = {1, 10, 31, 36, 44, 51, 54, 61}
TEST_SIZE, VAL_SIZE = 19, 13

OUT = Path(__file__).resolve().parent / "splits.json"


def build() -> dict:
    grouped = {i for g in GROUPS for i in g}
    groups = [sorted(g) for g in GROUPS] + [[i] for i in IDS if i not in grouped]
    groups.sort(key=lambda g: g[0])

    train, val, test = [], [], []
    rest = []
    for g in groups:
        (train if FORCED_TRAIN & set(g) else rest).append(g)
    train = [i for g in train for i in g]

    random.Random(SEED).shuffle(rest)
    for g in rest:
        if len(test) + len(g) <= TEST_SIZE:
            test += g
        elif len(val) + len(g) <= VAL_SIZE:
            val += g
        else:
            train += g

    split = {
        "seed": SEED,
        "train": sorted(train),
        "val": sorted(val),
        "test": sorted(test),
        "groups": {f"g{n}": g for n, g in enumerate(sorted(GROUPS))},
        "forced_train": sorted(FORCED_TRAIN),
    }
    check(split)
    return split


def check(split: dict) -> None:
    parts = [set(split[k]) for k in ("train", "val", "test")]
    assert sum(len(p) for p in parts) == len(IDS) and set().union(*parts) == set(IDS), "IDs lost or duplicated"
    for g in GROUPS:
        assert sum(bool(set(g) & p) for p in parts) == 1, f"group {g} is split"
    assert FORCED_TRAIN <= parts[0], "a forced scenario is not in train"


def main() -> None:
    split = build()
    OUT.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    print({k: len(split[k]) for k in ("train", "val", "test")}, "->", OUT.name)


if __name__ == "__main__":
    main()
