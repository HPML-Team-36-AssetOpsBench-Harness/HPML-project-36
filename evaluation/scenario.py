"""Scenario loading.

Scenario files are proprietary. They live in $SCENARIO_DATA_DIR, outside this repo,
and must not be opened by AI coding tools. `load_scenario` is intentionally left for a
team member with data access to implement.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Scenario:
    id: str
    question: str                                  # given to the agent verbatim
    manifest: dict = field(default_factory=dict)   # which data the MCP environment exposes
    ground_truth: object = None                    # evaluator only; never pass to the harness


def data_dir() -> Path:
    raw = os.environ.get("SCENARIO_DATA_DIR")
    if not raw:
        raise RuntimeError("Set SCENARIO_DATA_DIR in .env to the private scenario folder.")
    path = Path(raw).expanduser().resolve()
    if path == REPO_ROOT or REPO_ROOT in path.parents:
        raise RuntimeError(f"SCENARIO_DATA_DIR must be outside the repo: {path}")
    return path


def load_scenario(scenario_id: str) -> Scenario:
    raise NotImplementedError("To be implemented by a team member with data access.")
