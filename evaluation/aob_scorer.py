"""Official AssetOpsBench scoring, called in the fork's own environment.

The fork's package is also named `evaluation`, so it cannot be imported here. One
subprocess scores a whole batch of (gold, answer) pairs with
`evaluation.scorers.static_json.evaluate_static_json`, the scorer behind the
benchmark's pass flag.
"""

from __future__ import annotations

import json
import subprocess

from common.paths import assetopsbench_dir, assetopsbench_env
from evaluation.scenario import load_scoring_metadata

_CHILD = r"""
import json, sys
from evaluation.models import Scenario
from evaluation.scorers.static_json import StaticJsonScorer
pairs = json.load(sys.stdin)
out = []
for gold, answer, metadata in pairs:
    scenario = Scenario.from_raw({'id': 'pair', 'type': 'structured', 'text': '',
                                 'expected_answer': gold, 'evaluation_metadata': metadata})
    scored = StaticJsonScorer()(scenario, answer, '')
    detail = dict(scored.details or {})
    detail['official_passed'] = scored.passed
    out.append(detail)
sys.stdout.write("\n@@SCORES@@" + json.dumps(out))
"""


def official_scores(pairs: list[tuple[str, str]], *, scenario_ids: list[str] | None = None) -> list[dict]:
    """Score (gold text, answer text) pairs. Returns the scorer's `to_dict()` per pair."""
    if not pairs:
        return []
    if scenario_ids is not None and len(scenario_ids) != len(pairs):
        raise ValueError('One scenario ID required per scoring pair')
    metadata = [load_scoring_metadata(sid) for sid in scenario_ids] if scenario_ids is not None else [None] * len(pairs)
    proc = subprocess.run(
        ["uv", "run", "--quiet", "python", "-c", _CHILD],
        input=json.dumps([[str(g), str(a), meta] for (g, a), meta in zip(pairs, metadata)]),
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
