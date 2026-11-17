from types import SimpleNamespace

import pytest

from optimize import bound_rollout


@pytest.mark.parametrize(('details', 'expected'), [
    ({'matched_keys': 1, 'exact_value_matches': 0}, ('value_mismatch',)),
    ({'missing_keys': ['PRIVATE_GOLD_KEY']}, ('output_structure_mismatch',)),
    ({'extra_keys': ['PRIVATE_MODEL_KEY']}, ('output_structure_mismatch',)),
    ({'missing_keys': ['PRIVATE_GOLD_KEY'], 'matched_keys': 2, 'exact_value_matches': 1},
     ('output_structure_mismatch', 'value_mismatch')),
    ({}, ()),
    ({'official_scorer': 'fcc', 'missing_keys': ['PRIVATE_KEY'], 'matched_keys': 1,
      'exact_value_matches': 0}, ()),
    ({'mode_key_match': 1.0, 'matched_keys': 1, 'exact_value_matches': 0}, ()),
])
def test_only_fixed_error_categories_leave_bound_rollout(monkeypatch, details, expected):
    import json
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question='PRIVATE_QUESTION'))
    result = SimpleNamespace(question='PRIVATE_QUESTION', answer='PRIVATE_ANSWER', trajectory=SimpleNamespace(turns=[]))
    record = bound_rollout.run_bound('1', 'prompt', lambda *args: result,
        lambda *args: {'official_passed': False, 'gold_value': 'PRIVATE_GOLD',
                      'rationale': 'PRIVATE_REASON', 'error_categories': ['PRIVATE_TAG'], **details})
    assert record.error_categories == expected
    feedback = record.training_feedback()
    assert feedback['error_categories'] == list(expected)
    assert set(feedback) == {'scenario_id', 'score', 'feedback', 'tool_counts', 'error_categories'}
    assert 'PRIVATE_' not in json.dumps(feedback)


def test_code_error_category_does_not_include_traceback_or_variable(monkeypatch):
    import json
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question='q'))
    calls = [SimpleNamespace(name='code_exec', input={'cmd': 'PRIVATE_CODE'},
        output="<shell_results>\n<exit_code>1</exit_code>\n<stdout></stdout>\n<stderr>Traceback (most recent call last):\nPRIVATE_PATH\nNameError: name 'PRIVATE_VARIABLE' is not defined\n</stderr>\n</shell_results>")]
    result = SimpleNamespace(question='q', answer='PRIVATE_ANSWER', trajectory=SimpleNamespace(turns=[SimpleNamespace(tool_calls=calls)]))
    # A recovered tool error is still useful feedback even if the final answer passes.
    record = bound_rollout.run_bound('1', 'prompt', lambda *args: result,
                                    lambda *args: {'official_passed': True, 'matched_keys': 1, 'exact_value_matches': 0})
    assert record.score == 1
    assert record.error_categories == ('code_name_error',)
    assert 'PRIVATE_' not in json.dumps(record.training_feedback())


def test_validation_never_collects_error_categories_or_produces_reflection(monkeypatch):
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question='q'))
    call = SimpleNamespace(name='code_exec', output='Traceback (most recent call last):\nNameError: PRIVATE_VALIDATION')
    result = SimpleNamespace(question='q', answer='a', trajectory=SimpleNamespace(turns=[SimpleNamespace(tool_calls=[call])]))
    record = bound_rollout.run_bound('5', 'prompt', lambda *args: result,
        lambda *args: {'official_passed': False, 'missing_keys': ['PRIVATE_VALIDATION']})
    assert record.error_categories == ()
    with pytest.raises(ValueError, match='Only training'):
        record.training_feedback()


def test_error_categories_reject_free_text_and_survive_json_roundtrip():
    import json
    from dataclasses import asdict
    record = bound_rollout.BoundRollout('1', 'i', 'q', 'a', 0.0, (0, 0, 0),
                                       error_categories=('value_mismatch',))
    reloaded = bound_rollout.BoundRollout(**json.loads(json.dumps(asdict(record))))
    assert reloaded.error_categories == ('value_mismatch',)
    for invalid in [('PRIVATE_GOLD',), 'value_mismatch', [None]]:
        with pytest.raises(ValueError, match='error categories') as exc:
            bound_rollout.BoundRollout('1', 'i', 'q', 'a', 0.0, (0, 0, 0), error_categories=invalid)
        assert 'PRIVATE_GOLD' not in str(exc.value)


@pytest.mark.parametrize(('name', 'output'), [
    ('wo__list_workorders', 'Traceback (most recent call last):\nNameError: private'),
    ('code_exec', 'The data mentions NameError: private'),
    ('code_exec', 'Traceback (most recent call last):\nValueError: private'),
])
def test_name_error_tag_requires_code_traceback(monkeypatch, name, output):
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question='q'))
    result = SimpleNamespace(question='q', answer='a', trajectory=SimpleNamespace(turns=[
        SimpleNamespace(tool_calls=[SimpleNamespace(name=name, output=output)])]))
    record = bound_rollout.run_bound('1', 'prompt', lambda *args: result,
                                    lambda *args: {'official_passed': False})
    assert record.error_categories == ()


@pytest.mark.parametrize(('exit_code', 'stdout', 'stderr', 'expected'), [
    (0, 'Traceback (most recent call last):\nNameError: example', '', ()),
    (1, 'Traceback (most recent call last):\nNameError: example', '', ()),
    (0, '', 'Traceback (most recent call last):\nNameError: handled', ()),
    (1, '', 'Traceback (most recent call last):\nNameError: PRIVATE_VARIABLE', ('code_name_error',)),
    (1, '', 'Traceback (most recent call last):\nValueError: PRIVATE_VARIABLE', ()),
    ('unknown', '', 'Traceback (most recent call last):\nNameError: example', ()),
])
def test_code_error_uses_exit_status_and_stderr(exit_code, stdout, stderr, expected):
    output = (f'<shell_results>\n<exit_code>{exit_code}</exit_code>\n<stdout>{stdout}</stdout>'
              f'\n<stderr>{stderr}</stderr>\n</shell_results>')
    assert bound_rollout._error_categories({}, [SimpleNamespace(name='code_exec', output=output)], True) == expected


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
