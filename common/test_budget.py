from concurrent.futures import ThreadPoolExecutor

import pytest

from common.budget import CallBudget, BudgetExceeded


def test_failed_attempt_consumes_a_slot_and_limit_is_hard(tmp_path):
    budget = CallBudget(2, tmp_path / 'calls.jsonl')
    budget.reserve('synthetic-model')
    budget.reserve('synthetic-model')
    with pytest.raises(BudgetExceeded):
        budget.reserve('synthetic-model')
    assert budget.used == 2
    assert len((tmp_path / 'calls.jsonl').read_text().splitlines()) == 2


def test_threaded_reservations_do_not_overshoot(tmp_path):
    budget = CallBudget(3, tmp_path / 'calls.jsonl')
    def try_reserve(_):
        try:
            budget.reserve('synthetic-model')
            return True
        except BudgetExceeded:
            return False
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert sum(pool.map(try_reserve, range(10))) == 3


def test_resume_keeps_previous_attempts(tmp_path):
    path = tmp_path / 'calls.jsonl'
    CallBudget(2, path).reserve('synthetic-model')
    resumed = CallBudget(2, path)
    resumed.reserve('synthetic-model')
    with pytest.raises(BudgetExceeded):
        resumed.reserve('synthetic-model')


def test_response_diagnostics_never_include_text_or_request_secrets(tmp_path):
    budget = CallBudget(2, tmp_path / 'calls.jsonl')
    budget.record_response({'model': 'synthetic-model', 'prompt': 'SECRET_SENTINEL',
                            'usage': {'prompt_tokens': 3},
                            'response': {'choices': [{'finish_reason': 'length',
                                'message': {'content': 'PRIVATE_SENTINEL'}}]}})
    text = (tmp_path / 'lm-responses.jsonl').read_text()
    assert 'PRIVATE_SENTINEL' not in text and 'SECRET_SENTINEL' not in text
    assert 'length' in text
