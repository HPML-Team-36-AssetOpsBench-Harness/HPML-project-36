import json
from types import SimpleNamespace

import pytest

from evaluation import aob_scorer


def test_test_metadata_is_blocked_before_scorer_runs(tmp_path, monkeypatch):
    monkeypatch.setenv('SCENARIO_DATA_DIR', str(tmp_path))
    def unexpected_run(*args, **kwargs):
        pytest.fail('scorer must not run before test access is authorized')
    monkeypatch.setattr(aob_scorer.subprocess, 'run', unexpected_run)
    with pytest.raises(PermissionError):
        aob_scorer.official_scores([('2', '2')], scenario_ids=['2'])


def test_explicit_test_scoring_passes_metadata_to_upstream(tmp_path, monkeypatch):
    folder = tmp_path / 'scenario_2'
    folder.mkdir()
    metadata = {'custom_synthetic': {'example': 17}}
    (folder / 'groundtruth_eval.json').write_text(json.dumps(metadata))
    monkeypatch.setenv('SCENARIO_DATA_DIR', str(tmp_path))
    monkeypatch.setattr(aob_scorer, 'assetopsbench_dir', lambda: tmp_path)
    monkeypatch.setattr(aob_scorer, 'assetopsbench_env', lambda: {})
    def fake_run(*args, **kwargs):
        assert json.loads(kwargs['input']) == [['2', '2', metadata]]
        return SimpleNamespace(returncode=0, stdout='@@SCORES@@[{"official_passed": true}]', stderr='')
    monkeypatch.setattr(aob_scorer.subprocess, 'run', fake_run)
    scores = aob_scorer.official_scores([('2', '2')], scenario_ids=['2'], allow_test=True)
    assert scores[0]['official_passed'] is True


def test_scenario_scoring_requires_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(aob_scorer, 'assetopsbench_dir', lambda: tmp_path)
    monkeypatch.setattr(aob_scorer.subprocess, 'run', lambda *args, **kwargs: pytest.fail('missing IDs must be rejected before scoring'))
    with pytest.raises(ValueError, match='scenario'):
        aob_scorer.official_scores([('2', '2')])


def test_non_deterministic_scorer_fails_before_invoking_bridge(tmp_path, monkeypatch):
    folder = tmp_path / 'scenario_1'
    folder.mkdir()
    (folder / 'scenario_meta.json').write_text(json.dumps({'scoring_method': 'llm_judge'}))
    monkeypatch.setenv('SCENARIO_DATA_DIR', str(tmp_path))
    monkeypatch.setattr(aob_scorer, 'assetopsbench_dir', lambda: tmp_path)
    def unexpected_run(*args, **kwargs):
        pytest.fail('unsupported scenario scorer must not be invoked as static_json')
    monkeypatch.setattr(aob_scorer.subprocess, 'run', unexpected_run)
    with pytest.raises(ValueError, match='llm_judge'):
        aob_scorer.official_scores([('2', '2')], scenario_ids=['1'])


def test_upstream_scorer_applies_test_metadata(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    repo = os.environ.get('ASSETOPSBENCH_TEST_DIR')
    if not repo or not (Path(repo) / 'src/evaluation/scorers/static_json.py').is_file():
        pytest.skip('Set ASSETOPSBENCH_TEST_DIR to an AssetOpsBench checkout')
    folder = tmp_path / 'scenario_2'
    folder.mkdir()
    (folder / 'scenario_meta.json').write_text(json.dumps({
        'match': 'numeric', 'relative_tolerance': 0.1,
    }))
    monkeypatch.setenv('SCENARIO_DATA_DIR', str(tmp_path))
    monkeypatch.setenv('ASSETOPSBENCH_DIR', repo)
    (tmp_path / 'scenario_1').mkdir()
    without = aob_scorer.official_scores([('100', '105')], scenario_ids=['1'])[0]
    with_metadata = aob_scorer.official_scores(
        [('100', '105')], scenario_ids=['2'], allow_test=True,
    )[0]
    assert without['official_passed'] is False
    assert with_metadata['official_passed'] is True


def test_missing_scenario_directory_cannot_silently_skip_metadata(tmp_path, monkeypatch):
    monkeypatch.setenv('SCENARIO_DATA_DIR', str(tmp_path))
    monkeypatch.setattr(aob_scorer, 'assetopsbench_dir', lambda: tmp_path)
    monkeypatch.setattr(aob_scorer.subprocess, 'run', lambda *args, **kwargs: pytest.fail('missing scenario must not be scored'))
    with pytest.raises(FileNotFoundError):
        aob_scorer.official_scores([('2', '2')], scenario_ids=['1'])
