"""Scenario loading.

Scenario files are proprietary. They live in $SCENARIO_DATA_DIR, outside this repo.
The answer is read only when asked for (`with_answer=True`), which only scoring code
does. Test scenario IDs and metadata require an explicit `allow_test=True` after the
method is frozen; this caller-controlled flag does not itself verify the freeze.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from common.paths import REPO_ROOT

SPLITS_FILE = REPO_ROOT / "splits" / "splits.json"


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


def load_split(name: str, *, allow_test: bool = False) -> list[str]:
    if name == "test" and not allow_test:
        raise PermissionError("Test scenarios stay closed until the final evaluation.")
    split = read_splits()
    return [str(i) for i in split[name]]


def read_splits() -> dict:
    """Fail closed if the frozen inventory or a known family is invalid."""
    split = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    lists = [split[name] for name in ("train", "val", "test")]
    parts = [set(values) for values in lists]
    inventory = set(range(1, 66)) - {62}
    if any(len(values) != len(part) for values, part in zip(lists, parts)):
        raise ValueError("duplicate scenario in split")
    if sum(map(len, parts)) != 64 or set().union(*parts) != inventory:
        raise ValueError("invalid split inventory or overlap")
    for group in split.get("groups", {}).values():
        if not set(group) <= inventory or sum(bool(set(group) & part) for part in parts) != 1:
            raise ValueError("known scenario family crosses partitions")
    if not set(split.get("forced_train", [])) <= parts[0]:
        raise ValueError("forced training scenario outside train")
    return split


def _check_not_test(scenario_id: str, allow_test: bool) -> None:
    split = read_splits()
    known = {str(i) for name in ("train", "val", "test") for i in split[name]}
    if str(scenario_id) not in known:
        raise ValueError("scenario ID outside the frozen inventory")
    if not allow_test and str(scenario_id) in {str(i) for i in split["test"]}:
        raise PermissionError(f"scenario {scenario_id} is a test scenario")


def load_scenario(scenario_id: str, *, with_answer: bool = False, allow_test: bool = False) -> Scenario:
    _check_not_test(scenario_id, allow_test)
    folder = data_dir() / f"scenario_{scenario_id}"
    manifest_text = (folder / "manifest.json").read_text(encoding="utf-8")
    return Scenario(
        id=str(scenario_id),
        question=(folder / "question.txt").read_text(encoding="utf-8"),
        manifest=json.loads(manifest_text),
        ground_truth=(folder / "groundtruth.txt").read_text(encoding="utf-8").strip() if with_answer else None,
        manifest_text=manifest_text,
    )


def load_scoring_metadata(scenario_id: str, *, allow_test: bool = False) -> dict | None:
    """Evaluator-only metadata, using the upstream loader's file/key mapping."""
    _check_not_test(scenario_id, allow_test)
    folder = data_dir() / f'scenario_{scenario_id}'
    if not folder.is_dir():
        raise FileNotFoundError(f'Scenario directory not found: {folder}')
    result = {}
    path = folder / 'groundtruth_eval.json'
    if path.exists():
        result.update(json.loads(path.read_text(encoding='utf-8')))
    for filename, key in [('scenario_meta.json', 'scenario_meta'), ('rubric.json', 'rubric'),
                          ('reference_answer.json', 'reference_answer')]:
        path = folder / filename
        if path.exists():
            result[key] = json.loads(path.read_text(encoding='utf-8'))
    return result or None
