"""AssetOpsBench deterministic scoring, called in the fork's own environment.

The fork's package is also named `evaluation`, so it cannot be imported here. One
subprocess uses the upstream evaluator for answer cleaning and scorer dispatch.
Only deterministic scorers are allowed; no model-based judge is invoked.
"""

from __future__ import annotations

import json
import subprocess

from common.paths import assetopsbench_dir, assetopsbench_env
from evaluation.scenario import load_scoring_metadata

_CHILD = r"""
import json, sys
from evaluation.models import Scenario, PersistedTrajectory
from evaluation.evaluator import Evaluator
pairs = json.load(sys.stdin)
out = []
for gold, answer, metadata in pairs:
    meta = (metadata or {}).get('scenario_meta')
    method = meta.get('scoring_method') if isinstance(meta, dict) else None
    scenario = Scenario.from_raw({'id': 'pair', 'type': 'structured', 'text': '',
                                 'expected_answer': gold, 'evaluation_metadata': metadata,
                                 'scoring_method': method})
    trajectory = PersistedTrajectory(run_id='pair', runner='stirrup-agent',
                                    model='unspecified', question='', answer=answer)
    scored = Evaluator(default_scorer='static_json')._score_one(scenario, trajectory).score
    detail = dict(scored.details or {})
    detail['official_passed'] = scored.passed
    detail['official_score'] = scored.score
    detail['official_scorer'] = scored.scorer
    out.append(detail)
sys.stdout.write("\n@@SCORES@@" + json.dumps(out))
"""


def official_scores(
    pairs: list[tuple[str, str]], *, scenario_ids: list[str] | None = None,
    allow_test: bool = False,
) -> list[dict]:
    """Score answers; callers explicitly opt in to test metadata after method freeze."""
    if scenario_ids is None:
        raise ValueError('Scenario scoring requires scenario IDs and their metadata')
    if not pairs:
        return []
    if len(scenario_ids) != len(pairs):
        raise ValueError('One scenario ID required per scoring pair')
    metadata = [load_scoring_metadata(sid, allow_test=allow_test) for sid in scenario_ids]
    for sid, item in zip(scenario_ids, metadata):
        scenario_meta = (item or {}).get('scenario_meta')
        method = scenario_meta.get('scoring_method') if isinstance(scenario_meta, dict) else None
        if method and method not in {'static_json', 'fcc', 'fmea'}:
            raise ValueError(f'Scenario {sid} uses unsupported scorer {method!r}')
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
