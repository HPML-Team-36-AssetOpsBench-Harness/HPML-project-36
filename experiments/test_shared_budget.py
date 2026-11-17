from types import SimpleNamespace
import asyncio
from decimal import Decimal

import pytest

from experiments.shared_budget import Budget, BudgetExceeded, metered_call


def test_rollout_and_reflection_share_reservations_and_settlement(tmp_path):
    budget = Budget.create(tmp_path/'budget.json', round_limit='0.15', prior_upper='19.80')
    async def response(**kwargs):
        return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=1000, completion_tokens=100))
    asyncio.run(metered_call(response, budget, 'rollout'))
    asyncio.run(metered_call(response, Budget(budget.path), 'reflection'))
    assert Decimal(budget.snapshot()['charged_upper_usd']) == Decimal('0.00018')
    assert len(budget.snapshot()['requests']) == 2
    budget.reserve('rollout')
    budget.reserve('reflection')
    with pytest.raises(BudgetExceeded):
        budget.reserve('rollout')


def test_unknown_usage_and_api_failures_keep_full_reservation(tmp_path):
    budget = Budget.create(tmp_path/'budget.json', round_limit='0.10')
    async def fail(**kwargs):
        raise RuntimeError('synthetic')
    with pytest.raises(RuntimeError):
        asyncio.run(metered_call(fail, budget, 'reflection'))
    called = False
    async def should_not_call(**kwargs):
        nonlocal called
        called = True
    with pytest.raises(BudgetExceeded):
        asyncio.run(metered_call(should_not_call, budget, 'rollout'))
    assert not called
    assert budget.snapshot()['charged_upper_usd'] == '0.0712'


def test_cumulative_cap_and_restart_do_not_reset_spend(tmp_path):
    path = tmp_path/'budget.json'
    Budget.create(path, prior_upper='19.95')
    with pytest.raises(BudgetExceeded):
        Budget(path).reserve('rollout')
    with pytest.raises(FileExistsError):
        Budget.create(path)
