"""Locations of private data and run outputs, read from `.env`.

All of these live outside the repo. See `.env.example`.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")


def _dir(name: str) -> Path:
    raw = os.environ.get(name)
    if not raw:
        raise RuntimeError(f"Set {name} in .env")
    path = Path(raw).expanduser().resolve()
    if path == REPO_ROOT or REPO_ROOT in path.parents:
        raise RuntimeError(f"{name} must be outside the repo: {path}")
    return path


def assetopsbench_dir() -> Path:
    """Checkout of the AssetOpsBench fork (official scorer, MCP servers, CouchDB loader)."""
    return _dir("ASSETOPSBENCH_DIR")


def out_dir() -> Path:
    """Where run outputs go. They contain private text, so never inside the repo."""
    path = _dir("HARNESS_OUT_DIR")
    path.mkdir(parents=True, exist_ok=True)
    return path


def baseline_aggregate() -> Path:
    return _dir("BASELINE_AGGREGATE")


def assetopsbench_env() -> dict[str, str]:
    """Environment for running Python inside the AssetOpsBench fork with `uv run`."""
    env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
    env["PYTHONUTF8"] = "1"
    if os.environ.get("ASSETOPSBENCH_PYTHON"):
        env["PYTHONPATH"] = str(assetopsbench_dir() / "src")
    return env


def assetopsbench_python() -> list[str]:
    """Use the fork's uv environment unless an explicit Python is configured."""
    executable = os.environ.get("ASSETOPSBENCH_PYTHON")
    return [executable] if executable else ["uv", "run", "--quiet", "python"]
