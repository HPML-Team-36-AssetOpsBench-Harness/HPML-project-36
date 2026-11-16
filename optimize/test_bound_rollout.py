from types import SimpleNamespace

import pytest

from optimize import bound_rollout


def test_result_score_and_feedback_are_bound_per_execution(monkeypatch):
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question='question ' + sid))
    calls = []
    def execute(question, instruction):
        calls.append(('execute', question, instruction))
        return SimpleNamespace(question=question, answer=instruction + ':answer',
                               trajectory=SimpleNamespace(turns=[]))
    def score(sid, answer):
        calls.append(('score', sid, answer))
        return {'official_passed': sid == '1'}
    first = bound_rollout.run_bound('1', 'prompt A', execute, score)
    second = bound_rollout.run_bound('5', 'prompt B', execute, score)
    assert first.scenario_id == '1'
    assert first.training_feedback()['score'] == 1
    assert second.score == 0
    with pytest.raises(ValueError):
        second.training_feedback()
    assert calls == [('execute', 'question 1', 'prompt A'), ('score', '1', 'prompt A:answer'),
                     ('execute', 'question 5', 'prompt B'), ('score', '5', 'prompt B:answer')]
    assert first.instruction_sha256 != second.instruction_sha256


def test_wrong_question_is_rejected_before_scoring(monkeypatch):
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question='expected'))
    def unexpected_score(*args):
        pytest.fail('mismatched result must not be scored')
    with pytest.raises(ValueError, match='question'):
        bound_rollout.run_bound('1', 'prompt', lambda *args: SimpleNamespace(question='other'), unexpected_score)


def test_invalid_scorer_flag_cannot_become_training_feedback(monkeypatch):
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question='q'))
    result = SimpleNamespace(question='q', answer='a', trajectory=SimpleNamespace(turns=[]))
    with pytest.raises(ValueError, match='official_passed'):
        bound_rollout.run_bound('1', 'prompt', lambda *args: result, lambda *args: {'official_passed': 'false'})


def test_bound_record_is_snapshot_and_loading_mismatch_stops_execution(monkeypatch):
    from dataclasses import FrozenInstanceError
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question='q'))
    result = SimpleNamespace(question='q', answer='a', trajectory=SimpleNamespace(turns=[]))
    record = bound_rollout.run_bound('1', 'prompt', lambda *args: result, lambda *args: {'official_passed': True})
    result.answer = 'changed later'
    assert record.training_feedback()['score'] == 1
    with pytest.raises(FrozenInstanceError):
        record.scenario_id = '5'
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id='5', question='q'))
    with pytest.raises(ValueError, match='ID mismatch'):
        bound_rollout.run_bound('1', 'prompt', lambda *args: pytest.fail('must not execute'), lambda *args: {})


@pytest.mark.parametrize('failure', ['timeout', 'agent_error', 'no_answer'])
def test_execution_failures_count_as_zero_and_do_not_call_scorer(monkeypatch, failure):
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question='q'))
    def execute(*args):
        if failure == 'timeout':
            raise TimeoutError('synthetic')
        if failure == 'agent_error':
            raise bound_rollout.RolloutExecutionError('synthetic')
        return SimpleNamespace(question='q', answer='', trajectory=SimpleNamespace(turns=[]))
    record = bound_rollout.run_bound('1', 'prompt', execute,
                                    lambda *args: pytest.fail('must not score failed execution'))
    assert record.score == 0
    assert record.status == failure
    assert record.training_feedback()['feedback'] == 'The execution did not complete.'


@pytest.mark.parametrize('details', [
    {'error': 'invalid_scenario_meta'},
    {'error': 'invalid_ground_truth'},
    {'parse_error': 'invalid_ground_truth'},
])
def test_scoring_configuration_errors_stop_before_feedback(monkeypatch, details):
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question='q'))
    result = SimpleNamespace(question='q', answer='2', trajectory=SimpleNamespace(turns=[]))
    with pytest.raises(ValueError, match='Scoring configuration'):
        bound_rollout.run_bound('1', 'prompt', lambda *args: result,
            lambda *args: {'official_passed': False, **details})


def test_bad_model_format_still_counts_as_completed_failure(monkeypatch):
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question='q'))
    result = SimpleNamespace(question='q', answer='not a number', trajectory=SimpleNamespace(turns=[]))
    record = bound_rollout.run_bound('1', 'prompt', lambda *args: result,
        lambda *args: {'official_passed': False, 'model': None})
    assert record.status == 'completed'
    assert record.score == 0
    assert record.training_feedback()['feedback'] == 'The answer did not pass.'
