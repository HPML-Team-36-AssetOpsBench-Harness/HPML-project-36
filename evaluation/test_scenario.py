import json
import pytest

from evaluation import scenario


def test_question_is_verbatim_and_answer_not_loaded(tmp_path, monkeypatch):
    folder = tmp_path / 'scenario_1'
    folder.mkdir()
    (folder / 'question.txt').write_text('  synthetic question\n')
    (folder / 'manifest.json').write_text('{}')
    # No groundtruth file exists: input loading must never require it.
    monkeypatch.setenv('SCENARIO_DATA_DIR', str(tmp_path))
    loaded = scenario.load_scenario('1')
    assert loaded.question == '  synthetic question\n'
    assert loaded.ground_truth is None


def test_test_and_unknown_ids_rejected_before_any_input_read():
    with pytest.raises(PermissionError):
        scenario.load_scenario('2')
    with pytest.raises((ValueError, PermissionError)):
        scenario.load_scenario('../outside')


def test_missing_split_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(scenario, 'SPLITS_FILE', tmp_path / 'missing.json')
    with pytest.raises((FileNotFoundError, RuntimeError)):
        scenario.load_scenario('1')


def test_known_groups_and_partitions_validated(tmp_path, monkeypatch):
    split = json.loads(scenario.SPLITS_FILE.read_text())
    split['train'].remove(49)
    split['test'].append(49)
    path = tmp_path / 'split.json'
    path.write_text(json.dumps(split))
    monkeypatch.setattr(scenario, 'SPLITS_FILE', path)
    with pytest.raises(ValueError):
        scenario.load_split('train')
