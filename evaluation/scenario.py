"""Scenario loading.

Scenario files are proprietary. They live in $SCENARIO_DATA_DIR, outside this repo.
The answer is read only when asked for (`with_answer=True`), which only scoring code
does. Test scenario IDs can only be listed with `allow_test=True`, which only the final
evaluation script passes.
"""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from common.paths import REPO_ROOT, out_dir

SPLITS_FILE = REPO_ROOT / "splits" / "splits.json"


def _frozen_ids(split: str) -> list[str] | None:
    """Use frozen experiment manifests without opening the combined split file."""
    raw = os.getenv(f"HPML_{split.upper()}_ONLY_MANIFEST")
    if not raw:
        return None
    path = Path(raw).resolve(strict=True)
    if not path.is_relative_to(out_dir()):
        raise ValueError("Frozen cohort manifest must be under HARNESS_OUT_DIR")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    ids = [str(sid) for sid in manifest["ids"]]
    stage, size = ("train-full", 32) if split == "train" else ("val", 13)
    if (manifest.get("stage") != stage or len(ids) != size
            or len(set(ids)) != size or not all(sid.isascii() and sid.isdecimal() for sid in ids)):
        raise ValueError(f"Expected a frozen {split} run manifest with {size} IDs")
    return ids


def _frozen_cohorts() -> dict[str, list[str]] | None:
    train = _frozen_ids("train")
    val = _frozen_ids("val")
    if val is not None:
        if train is None or set(train).intersection(val):
            raise ValueError("Frozen Val requires a disjoint frozen Train corpus for examples")
        return {"train": train, "val": val}
    return {"train": train} if train is not None else None


@dataclass(frozen=True)
class Scenario:
    id: str
    question: str                                  # given to the agent verbatim
    manifest: dict = field(default_factory=dict)   # which data the MCP environment exposes
    ground_truth: object = None                    # evaluator only; never pass to the harness
    manifest_text: str = ""


def data_dir() -> Path:
    raw = os.environ.get("SCENARIO_DATA_DIR")
    if not raw:
        raise RuntimeError("Set SCENARIO_DATA_DIR in .env to the private scenario folder.")
    path = Path(raw).expanduser().resolve()
    if path == REPO_ROOT or REPO_ROOT in path.parents:
        raise RuntimeError(f"SCENARIO_DATA_DIR must be outside the repo: {path}")
    return path


_FINAL = False  # set only inside final_evaluation()


@contextlib.contextmanager
def final_evaluation():
    """Open the test split, for the one final evaluation only (evaluation/run_final.py)."""
    global _FINAL
    previous, _FINAL = _FINAL, True
    try:
        yield
    finally:
        _FINAL = previous


def load_split(name: str, *, allow_test: bool = False) -> list[str]:
    cohorts = _frozen_cohorts()
    if cohorts is not None:
        if name not in cohorts:
            raise PermissionError("This run is restricted to the frozen cohorts")
        return cohorts[name]
    allow_test = allow_test or _FINAL
    if name == "test" and not allow_test:
        raise PermissionError("Test scenarios stay closed until the final evaluation (evaluation/run_final.py).")
    split = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    return [str(i) for i in split[name]]


def _check_not_test(scenario_id: str, allow_test: bool) -> None:
    cohorts = _frozen_cohorts()
    if cohorts is not None:
        if not any(str(scenario_id) in ids for ids in cohorts.values()):
            raise PermissionError("Scenario is outside the frozen cohorts")
        return
    if allow_test or _FINAL or not SPLITS_FILE.exists():
        return
    test = {str(i) for i in json.loads(SPLITS_FILE.read_text(encoding="utf-8"))["test"]}
    if str(scenario_id) in test:
        raise PermissionError(f"scenario {scenario_id} is a test scenario")


def load_scenario(scenario_id: str, *, with_answer: bool = False, allow_test: bool = False) -> Scenario:
    _check_not_test(scenario_id, allow_test)
    folder = data_dir() / f"scenario_{scenario_id}"
    manifest_text = (folder / "manifest.json").read_text(encoding="utf-8")
    return Scenario(
        id=str(scenario_id),
        question=(folder / "question.txt").read_text(encoding="utf-8").strip(),
        manifest=json.loads(manifest_text),
        ground_truth=(folder / "groundtruth.txt").read_text(encoding="utf-8").strip() if with_answer else None,
        manifest_text=manifest_text,
    )
