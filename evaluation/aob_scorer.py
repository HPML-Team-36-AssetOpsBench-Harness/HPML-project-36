"""Official AssetOpsBench scoring, called in the fork's own environment.

The fork's package is also named `evaluation`, so it cannot be imported here. One
subprocess scores a whole batch of (gold, answer) pairs with
`evaluation.scorers.static_json.evaluate_static_json`, the scorer behind the
benchmark's pass flag.
"""

from __future__ import annotations

import json
import subprocess

from common.paths import assetopsbench_dir, assetopsbench_env, assetopsbench_python

_CHILD = r"""
import json, sys
from evaluation.scorers.static_json import evaluate_static_json
pairs = json.load(sys.stdin)
out = [evaluate_static_json(g, a).to_dict() for g, a in pairs]
sys.stdout.write("\n@@SCORES@@" + json.dumps(out))
"""


def official_scores(pairs: list[tuple[str, str]]) -> list[dict]:
    """Score (gold text, answer text) pairs. Returns the scorer's `to_dict()` per pair."""
    if not pairs:
        return []
    proc = subprocess.run(
        [*assetopsbench_python(), "-c", _CHILD],
        input=json.dumps([[str(g), str(a)] for g, a in pairs]),
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=assetopsbench_dir(),
        env=assetopsbench_env(),
        timeout=600,
    )
    if proc.returncode != 0 or "@@SCORES@@" not in proc.stdout:
        raise RuntimeError(f"official scorer failed ({proc.returncode}): {proc.stderr[-2000:]}")
    return json.loads(proc.stdout.rsplit("@@SCORES@@", 1)[1])
