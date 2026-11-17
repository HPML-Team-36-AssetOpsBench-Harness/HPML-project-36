import pytest
from experiments.openai_train3 import reserve_attempt, reported_cost


def test_attempt_budget_counts_failures_and_never_resets(tmp_path):
    path = tmp_path / 'attempts.jsonl'
    assert reserve_attempt(path, limit=2) == 1
    assert reserve_attempt(path, limit=2) == 2
    with pytest.raises(RuntimeError):
        reserve_attempt(path, limit=2)


def test_cost_includes_all_output_tokens():
    assert reported_cost(1_000_000, 1_000_000) == pytest.approx(0.45)
