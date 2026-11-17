"""All rates, clients, histories and responses here are synthetic."""
import asyncio
from decimal import Decimal
import socket
from types import SimpleNamespace as NS

import pytest

from experiments import shared_budget as sb


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Offline tests must not open network connections')
    monkeypatch.setattr(socket.socket, 'connect', forbidden)


def config(**changes):
    from experiments.api_config import APIConfig
    values = dict(provider='tokenrouter', base_url='https://router.example/v1',
        model='qwen/qwen3.8-max', response_models=['qwen-test-snapshot'],
        input_per_million='1', output_per_million='2', max_input_tokens=100000,
        max_output_tokens=64000, pricing_source='SYNTHETIC TEST RATES ONLY')
    return APIConfig.from_dict({**values, **changes})


def test_budget_accepts_explicit_provider_pricing(tmp_path):
    cfg=config();b=sb.Budget.create(tmp_path/'budget.json',api_config=cfg)
    assert b.snapshot()['model']==cfg.model
    assert b.snapshot()['api_config']==cfg.to_dict()


def test_missing_prices_rejected_before_file_or_client(tmp_path):
    with pytest.raises(ValueError):
        config(input_per_million=None)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('changes', [dict(input_per_million='0'),dict(output_per_million='NaN'),
    dict(input_per_million=True),dict(max_output_tokens=True),dict(response_models=[]),
    dict(base_url='https://user:secret@router.example/v1'),dict(api_key='must-not-be-in-config')])
def test_invalid_or_secret_bearing_configuration_rejected(changes):
    with pytest.raises(ValueError):config(**changes)


def test_shipped_template_cannot_start_until_prices_confirmed():
    from pathlib import Path
    from experiments.api_config import APIConfig
    with pytest.raises(ValueError):
        APIConfig.load(Path(__file__).with_name('qwen-config.example.json'))


def test_qwen_rollout_reflection_use_same_rates_and_record_actual_model(tmp_path):
    cfg = config()
    budget = sb.Budget.create(tmp_path/'budget.json', api_config=cfg, prior_upper='0.66323100')
    seen = []
    async def fake(**kwargs):
        seen.append(kwargs)
        return NS(model='qwen-test-snapshot', usage=NS(prompt_tokens=1000, completion_tokens=100,
            total_tokens=1100, prompt_tokens_details=NS(cached_tokens=500),
            completion_tokens_details=NS(reasoning_tokens=80)))
    for stage in ('rollout', 'reflection'):
        asyncio.run(sb.metered_call(fake,budget,stage,model=cfg.model,max_completion_tokens=64))
    data = budget.snapshot()
    assert Decimal(data['charged_upper_usd']) == Decimal('0.0024')
    assert Decimal(data['cumulative_upper_usd']) == Decimal('0.66563100')
    assert [r['actual_model'] for r in data['requests']] == ['qwen-test-snapshot']*2
    assert data['requests'][0]['request_parameters']['max_completion_tokens'] == 64
    assert 'messages' not in data['requests'][0]['request_parameters']
    assert sb.Budget(budget.path).snapshot() == data
    assert len(seen) == 2


@pytest.mark.parametrize('bad', ['missing', 'bool', 'negative', 'too_large', 'total', 'reasoning', 'model'])
def test_invalid_usage_or_model_keeps_reservation_and_halts(tmp_path,bad):
    cfg = config();budget = sb.Budget.create(tmp_path/'budget.json',api_config=cfg)
    usage = dict(prompt_tokens=1000,completion_tokens=100,total_tokens=1100)
    if bad=='bool':usage['prompt_tokens']=True
    if bad=='negative':usage['completion_tokens']=-1
    if bad=='too_large':usage['prompt_tokens']=100001
    if bad=='total':usage['total_tokens']=999
    if bad=='reasoning':usage['completion_tokens_details']={'reasoning_tokens':101}
    async def fake(**kwargs):
        return NS(model='wrong' if bad=='model' else 'qwen-test-snapshot',
                  usage=None if bad=='missing' else usage)
    with pytest.raises((ValueError,RuntimeError)):
        asyncio.run(sb.metered_call(fake,budget,'rollout',model=cfg.model))
    state=budget.snapshot()
    assert state['requests'][0]['status']=='reserved'
    assert Decimal(state['charged_upper_usd'])==Decimal('0.228')
    async def forbidden(**kwargs):pytest.fail('must stop with unresolved charge')
    with pytest.raises(RuntimeError):
        asyncio.run(sb.metered_call(forbidden,budget,'reflection',model=cfg.model))


@pytest.mark.parametrize('prior,limit', [('19.80','2'),('0','0.20')])
def test_qwen_caps_prevent_client_call(tmp_path,prior,limit):
    cfg=config();b=sb.Budget.create(tmp_path/'budget.json',api_config=cfg,prior_upper=prior,round_limit=limit)
    async def forbidden(**kwargs):pytest.fail('budget must stop before API')
    with pytest.raises(sb.BudgetExceeded):
        asyncio.run(sb.metered_call(forbidden,b,'reflection',model=cfg.model))
    assert b.snapshot()['requests']==[]


def test_api_error_preserves_qwen_reservation(tmp_path):
    cfg=config();b=sb.Budget.create(tmp_path/'budget.json',api_config=cfg)
    async def error(**kwargs):raise TimeoutError('synthetic')
    with pytest.raises(TimeoutError):
        asyncio.run(sb.metered_call(error,b,'rollout',model=cfg.model))
    assert b.snapshot()['requests'][0]['status']=='reserved'
    assert Decimal(b.snapshot()['charged_upper_usd'])==cfg.reservation


def test_wrong_request_model_rejected_before_reservation(tmp_path):
    cfg=config();b=sb.Budget.create(tmp_path/'budget.json',api_config=cfg)
    async def forbidden(**kwargs):pytest.fail('model mismatch must stop')
    with pytest.raises(ValueError):
        asyncio.run(sb.metered_call(forbidden,b,'rollout',model=sb.MODEL))
    assert b.snapshot()['requests']==[]


def test_config_drift_on_resume_rejected(tmp_path):
    cfg=config();b=sb.Budget.create(tmp_path/'budget.json',api_config=cfg)
    with pytest.raises(ValueError,match='configuration'):
        sb.Budget(b.path,api_config=config(output_per_million='3'))
    with pytest.raises(FileExistsError):
        sb.Budget.create(b.path,api_config=cfg)


def test_mixed_model_history_not_repriced_or_double_counted(tmp_path):
    from experiments.gepa_one_round import previous_upper_bound
    from experiments.test_budget_history import PILOTS
    for name in PILOTS:
        folder=tmp_path/name;folder.mkdir()
        (folder/'attempts.jsonl').write_text('');(folder/'usage.jsonl').write_text('')
    old=tmp_path/'gepa-one-round-old';old.mkdir()
    legacy=sb.Budget.create(old/'budget.json')
    legacy.settle(legacy.reserve('rollout'),NS(prompt_tokens=1000,completion_tokens=100))
    (old/'summary.json').write_text('{"status":"completed"}')
    old_bytes=legacy.path.read_bytes()
    prior=previous_upper_bound(tmp_path)
    new=tmp_path/'gepa-one-round-qwen';new.mkdir()
    b=sb.Budget.create(new/'budget.json',api_config=config(),prior_upper=str(prior))
    b.settle(b.reserve('rollout'),NS(prompt_tokens=1000,completion_tokens=100))
    (new/'summary.json').write_text('{"status":"completed"}')
    before=b.path.read_bytes()
    for _ in range(3):assert previous_upper_bound(tmp_path)==Decimal('0.00129')
    assert legacy.path.read_bytes()==old_bytes and b.path.read_bytes()==before
    resume_prior=previous_upper_bound(tmp_path,exclude_round=new)
    sb.Budget(b.path,api_config=config()).carry_prior(resume_prior)
    assert Decimal(b.snapshot()['cumulative_upper_usd'])==Decimal('0.00129')


def test_real_reflection_request_uses_config_and_same_budget(tmp_path):
    from experiments import gepa_one_round as run
    assert hasattr(run, 'request_reflection')
    cfg=config();b=sb.Budget.create(tmp_path/'budget.json',api_config=cfg)
    seen=[]
    class FakeClient:
        def __init__(self, **kwargs):
            assert kwargs==dict(api_key='synthetic',base_url=cfg.base_url,max_retries=0,timeout=600)
            self.chat=NS(completions=NS(create=self.create))
        async def __aenter__(self):return self
        async def __aexit__(self,*args):pass
        async def create(self, **kwargs):
            seen.append(kwargs)
            return NS(model='qwen-test-snapshot',usage=NS(prompt_tokens=100,completion_tokens=10))
    row=dict(scenario_id='1',score=0,feedback='The answer did not pass.',
             tool_counts=dict(mcp=0,code=0,other=0),error_categories=[])
    asyncio.run(run.request_reflection('synthetic',b,'seed',[row],client_factory=FakeClient))
    assert seen[0]['model']==cfg.model and seen[0]['max_completion_tokens']==16384
    assert b.snapshot()['requests'][0]['stage']=='reflection'
    assert Decimal(b.snapshot()['charged_upper_usd'])==Decimal('0.00012')


def test_controller_requires_config_before_history_or_private_inputs(tmp_path):
    from experiments.gepa_one_round import _controller
    with pytest.raises(ValueError,match='API configuration'):
        _controller(NS(output=tmp_path/'gepa-one-round-qwen',resume=False),{'api_key':'synthetic'})
    assert list(tmp_path.iterdir())==[]
