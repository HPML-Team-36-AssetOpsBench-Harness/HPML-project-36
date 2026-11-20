import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gepa
from gepa.core.adapter import EvaluationBatch

from stirrup_gepa import StirrupAdapter


def test_candidate_checkpoint_and_reflection(tmp_path):
    folder = tmp_path / "scenario_1"
    folder.mkdir()
    (folder / "question.txt").write_text("Count colors.")
    (folder / "groundtruth.txt").write_text('{"red": 2, "blue": 1}')
    args = SimpleNamespace(scenarios=tmp_path, out=tmp_path / "results",
                           prepare=Path("prepare"), rollout=Path("rollout"))
    adapter = StirrupAdapter(args)
    candidate = {"instructions": "Count carefully."}
    reply = SimpleNamespace(stdout=json.dumps(dict(answer='{"red": 2, "blue": 5}',
                                                    tool_calls={"code": 1})))
    with patch("stirrup_gepa.subprocess.run", side_effect=[None, reply]) as run:
        first = adapter.evaluate([1], candidate, capture_traces=True)
        repeated = adapter.evaluate([1], candidate, capture_traces=True)
        assert run.call_count == 2
        assert json.loads(run.call_args.kwargs["input"]) == {
            "question": "Count colors.", "prompt": "Count carefully."}
    assert first.scores == repeated.scores == [0.5]
    assert first.outputs[0]["strict"] == 0
    feedback = adapter.make_reflective_dataset(candidate, first, ["instructions"])
    assert "code" in feedback["instructions"][0]["Feedback"]


def test_upstream_gepa_proposes_and_selects_a_prompt(tmp_path):
    adapter = StirrupAdapter(SimpleNamespace(out=tmp_path))
    seed = {"instructions": "Count loosely."}
    improved = {"instructions": "Count carefully."}

    def evaluate(batch, candidate, capture_traces=False):
        score = float(candidate == improved)
        rows = [dict(key_accuracy=score, strict=score, tool_calls={}) for _ in batch]
        return EvaluationBatch(outputs=rows, scores=[score] * len(batch),
                               trajectories=rows if capture_traces else None)

    with patch.object(adapter, "evaluate", side_effect=evaluate):
        result = gepa.optimize(seed, [1], [2], adapter=adapter, max_metric_calls=8,
                               reflection_lm=lambda _: "```\nCount carefully.\n```")
    assert result.best_candidate == improved
