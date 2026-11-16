"""Offline tests for training isolation, privacy and candidate provenance."""
import json
import os
import subprocess
from types import SimpleNamespace

import pytest

import optimize.gepa_artifacts as artifacts


@pytest.fixture
def private_dir(tmp_path, monkeypatch):
    directory = tmp_path / 'private'
    directory.mkdir(mode=0o700)
    monkeypatch.setenv('GEPA_PRIVATE_OUT_DIR', str(directory))
    return directory


def fake_observation(scenario_id):
    result = SimpleNamespace(question='SECRET_QUESTION', answer='SECRET_ANSWER',
        trajectory=SimpleNamespace(turns=[SimpleNamespace(tool_calls=[
            SimpleNamespace(name='wo__fetch', input={'secret': 'SECRET_INPUT'}, output='SECRET_OUTPUT'),
            SimpleNamespace(name='code_exec', input={}, output='SECRET_CODE')])]))
    return SimpleNamespace(scenario_id=scenario_id, result=result)


def test_train_only_reflection_uses_split_and_never_exports_raw_content():
    record = artifacts.reflective_record(fake_observation('1'), score=0.0, feedback_code='incorrect')
    assert record == {'scenario_id': '1', 'score': 0.0, 'feedback': 'The answer did not pass.',
                      'tool_counts': {'mcp': 1, 'code': 1, 'other': 0}}
    assert 'SECRET_' not in json.dumps(record)
    for scenario_id in ['2', '5', '62', '../1']:
        with pytest.raises(ValueError):
            artifacts.reflective_record(fake_observation(scenario_id), score=0.0, feedback_code='incorrect')
    with pytest.raises(ValueError):
        artifacts.reflective_record(fake_observation('1'), score=0, feedback_code='SECRET_FEEDBACK')


def test_candidate_roundtrip_and_provenance_validation(private_dir, monkeypatch):
    monkeypatch.setattr(artifacts, '_verified_prompt', lambda instruction: instruction + '\nfixed suffix')
    path = private_dir / 'candidate.json'
    artifacts.save_candidate(path, 'synthetic candidate')
    assert os.stat(path).st_mode & 0o777 == 0o600
    assert artifacts.load_candidate(path) == 'synthetic candidate'
    for field, value in [('baseline_commit', 'wrong'), ('baseline_prompt_sha256', 'wrong'),
                         ('instruction_sha256', 'wrong'), ('full_prompt_sha256', 'wrong'),
                         ('schema_version', 99), ('configuration', {})]:
        document = json.loads(path.read_text())
        document[field] = value
        altered = private_dir / (field + '.json')
        altered.write_text(json.dumps(document))
        with pytest.raises(ValueError):
            artifacts.load_candidate(altered)
    monkeypatch.setattr(artifacts, '_verified_prompt', lambda instruction: instruction + '\nchanged suffix')
    with pytest.raises(ValueError):
        artifacts.load_candidate(path)
    path.write_text('{')
    with pytest.raises(ValueError):
        artifacts.load_candidate(path)


def test_private_dir_must_not_be_git_repo_or_world_accessible(tmp_path, monkeypatch):
    repo = tmp_path / 'outer'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    hidden = repo / 'private'
    hidden.mkdir(mode=0o700)
    monkeypatch.setenv('GEPA_PRIVATE_OUT_DIR', str(hidden))
    with pytest.raises(ValueError, match='Git'):
        artifacts.save_candidate(hidden / 'candidate.json', 'candidate')
    public = tmp_path / 'public'
    public.mkdir(mode=0o755)
    public.chmod(0o755)
    monkeypatch.setenv('GEPA_PRIVATE_OUT_DIR', str(public))
    with pytest.raises(ValueError, match='private'):
        artifacts.save_candidate(public / 'candidate.json', 'candidate')


def test_cannot_write_outside_configured_private_dir(private_dir):
    with pytest.raises(ValueError, match='configured'):
        artifacts.save_candidate(private_dir.parent / 'other.json', 'candidate')


@pytest.mark.parametrize(('score', 'code'), [(1, 'incorrect'), (0, 'correct'), (1, 'execution_error')])
def test_reflection_rejects_contradictory_score_and_feedback(score, code):
    with pytest.raises(ValueError, match='inconsistent'):
        artifacts.reflective_record(fake_observation('1'), score=score, feedback_code=code)


@pytest.mark.parametrize(('score', 'code', 'message'), [
    (1, 'correct', 'The answer passed.'),
    (0, 'incorrect', 'The answer did not pass.'),
    (0, 'execution_error', 'The execution did not complete.'),
])
def test_reflection_accepts_consistent_outcomes(score, code, message):
    record = artifacts.reflective_record(fake_observation('1'), score=score, feedback_code=code)
    assert record['score'] == score
    assert record['feedback'] == message
