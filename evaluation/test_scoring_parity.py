"""Compare bridge scores with the original evaluator using synthetic files only."""
import json
import os
from pathlib import Path
import subprocess

import pytest

from evaluation.aob_scorer import official_scores
from common.paths import assetopsbench_env


def test_bridge_matches_baseline_evaluator(tmp_path, monkeypatch):
    repo = os.environ.get('ASSETOPSBENCH_TEST_DIR')
    if not repo:
        pytest.skip('Set ASSETOPSBENCH_TEST_DIR')
    monkeypatch.setenv('SCENARIO_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('ASSETOPSBENCH_DIR', repo)
    cases = [
        ('1', '{"a":2,"b":0}', '<think>{"a":999}</think> {"a":2,"b":0}', {}),
        ('4', '100', '<THINK>wrong 0</THINK>105', {'match':'numeric','relative_tolerance':0.1}),
        ('8', '100', '105', {'scoring_method':'fcc','match':'numeric','numeric_tolerance':1}),
        ('10', '100', '101', {'scoring_method':'fcc','match':'numeric','numeric_tolerance':1}),
        ('11', '2', '', {}),
        ('17', '{"asset":"Synthetic fan","failure_modes":{"A":""}}',
         '{"asset":"Synthetic fan","failure_modes":{"A":""}}',
         {'scoring_method':'fmea','tag':'asset_modes'}),
    ]
    traces = tmp_path / 'traces'
    traces.mkdir()
    for sid, gold, answer, meta in cases:
        folder = tmp_path / ('scenario_' + sid)
        folder.mkdir()
        (folder / 'groundtruth.txt').write_text(gold)
        (folder / 'question.txt').write_text('synthetic question')
        (folder / 'scenario_meta.json').write_text(json.dumps(meta))
        (traces / (sid + '.json')).write_text(json.dumps(dict(run_id='synthetic-'+sid, scenario_id=sid,
            runner='stirrup-agent', model='synthetic', question='synthetic question', answer=answer)))
    script = '''import json,sys
from pathlib import Path
from evaluation.evaluator import Evaluator
report = Evaluator(default_scorer='static_json').evaluate(trajectories_path=Path(sys.argv[1])/'traces', scenarios_paths=[Path(sys.argv[1])])
print(json.dumps([{'id':r.scenario_id,'passed':r.score.passed,'score':r.score.score,'scorer':r.score.scorer} for r in report.results]))
'''
    baseline = subprocess.run([str(Path(repo)/'.venv/bin/python'), '-c', script, str(tmp_path)],
        cwd=repo, env=assetopsbench_env(), capture_output=True, text=True, check=True, timeout=30)
    expected = {r['id']:r for r in json.loads(baseline.stdout)}
    actual = official_scores([(gold,answer) for sid,gold,answer,meta in cases], scenario_ids=[c[0] for c in cases])
    assert len(expected) == len(actual) == len(cases)
    for case, value in zip(cases, actual):
        row = expected[case[0]]
        assert value['official_passed'] == row['passed']
        assert value['official_score'] == row['score']
        assert value['official_scorer'] == row['scorer']


def test_invalid_upstream_metadata_stops_bound_rollout(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from optimize import bound_rollout

    repo = os.environ.get('ASSETOPSBENCH_TEST_DIR')
    if not repo:
        pytest.skip('Set ASSETOPSBENCH_TEST_DIR')
    folder = tmp_path / 'scenario_1'
    folder.mkdir()
    (folder / 'scenario_meta.json').write_text(json.dumps({'match':'numeric','relative_tolerance':-1}))
    monkeypatch.setenv('SCENARIO_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('ASSETOPSBENCH_DIR', repo)
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question='synthetic'))
    result = SimpleNamespace(question='synthetic', answer='2', trajectory=SimpleNamespace(turns=[]))
    with pytest.raises(ValueError, match='Scoring configuration'):
        bound_rollout.run_bound('1', 'synthetic prompt', lambda *args: result,
            lambda sid, answer: official_scores([('2', answer)], scenario_ids=[sid])[0])


@pytest.mark.parametrize(('answer', 'expected'), [
    ('{"count":105}', ()),  # inclusive 5% boundary
    ('{"count":105,"extra":1}', ('output_structure_mismatch',)),
    ('{"count":106}', ('value_mismatch',)),
    ('{}', ('output_structure_mismatch',)),
    ('{"other":1}', ('output_structure_mismatch',)),
])
def test_numeric_feedback_follows_real_scorer_tolerance(tmp_path, monkeypatch, answer, expected):
    from types import SimpleNamespace
    from optimize import bound_rollout
    repo = os.environ.get('ASSETOPSBENCH_TEST_DIR')
    if not repo:
        pytest.skip('Set ASSETOPSBENCH_TEST_DIR')
    folder = tmp_path / 'scenario_1'
    folder.mkdir()
    (folder / 'scenario_meta.json').write_text(json.dumps({'match':'numeric', 'relative_tolerance':0.05}))
    monkeypatch.setenv('SCENARIO_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('ASSETOPSBENCH_DIR', repo)
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question='synthetic'))
    result = SimpleNamespace(question='synthetic', answer=answer, trajectory=SimpleNamespace(turns=[]))
    record = bound_rollout.run_bound('1', 'synthetic prompt', lambda *args: result,
        lambda sid, value: official_scores([('{"count":100}', value)], scenario_ids=[sid])[0])
    assert record.error_categories == expected
    feedback = record.training_feedback()
    assert feedback['error_categories'] == list(expected)
    assert record.score == float(answer == '{"count":105}')
    assert set(feedback) == {'scenario_id', 'score', 'feedback', 'tool_counts', 'error_categories'}
