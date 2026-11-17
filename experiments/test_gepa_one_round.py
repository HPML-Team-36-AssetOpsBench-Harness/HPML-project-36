import hashlib
import json

import pytest

from experiments.gepa_one_round import OneProposal, TRAIN, VAL, optimize_once, reflection_records
from experiments.shared_budget import BudgetExceeded
from optimize.bound_rollout import BoundRollout


def test_single_proposal_full_engine_and_frozen_validation():
    cache = {}
    seen = []
    def rollout(sid, instruction):
        assert sid in TRAIN+VAL
        key = (sid, instruction)
        if key not in cache:
            seen.append(key)
            cache[key] = BoundRollout(sid, hashlib.sha256(instruction.encode()).hexdigest(),
                'PRIVATE_QUESTION_HASH', 'PRIVATE_ANSWER_HASH', float(instruction == 'proposal'),
                (1,1,1), error_categories=('value_mismatch',) if sid in TRAIN and instruction=='seed' else ())
        return cache[key]
    reflected = []
    def reflect(instruction, records):
        reflected.append(records)
        assert {r['scenario_id'] for r in records} == set(TRAIN)
        assert 'PRIVATE_' not in json.dumps(records)
        return 'proposal'
    proposer = OneProposal(reflect)
    optimize_once('seed', rollout, proposer)
    assert len(reflected) == 1
    assert len(seen) == 12
    assert {sid for sid,instruction in seen if instruction=='proposal'} == set(TRAIN+VAL)
    with pytest.raises(ValueError, match='Only one'):
        proposer({'instruction':'seed'}, {'instruction':reflected[0]}, ['instruction'])


@pytest.mark.parametrize('sid', VAL)
def test_validation_rejected_at_paid_reflection_boundary(sid):
    row = {'scenario_id':sid, 'score':0, 'feedback':'The answer did not pass.',
           'tool_counts':{'mcp':0,'code':0,'other':0}, 'error_categories':[]}
    with pytest.raises(ValueError, match='Only approved training'):
        reflection_records({'instruction':[row]})


def test_reference_fields_rejected_before_reflector_is_called():
    row = {'scenario_id':'1','score':0,'feedback':'The answer did not pass.',
           'tool_counts':{'mcp':0,'code':0,'other':0}, 'error_categories':[],
           'gold':'PRIVATE_REFERENCE'}
    proposer = OneProposal(lambda *args: pytest.fail('must not call reflector'))
    with pytest.raises(ValueError, match='Unexpected reflection fields'):
        proposer({'instruction':'seed'},{'instruction':[row]},['instruction'])


def test_budget_exception_stops_gepa_without_retry():
    calls = []
    def rollout(sid, instruction):
        calls.append((sid,instruction))
        raise BudgetExceeded('synthetic')
    with pytest.raises(BudgetExceeded):
        optimize_once('seed', rollout, OneProposal(lambda *args: pytest.fail('no reflection')))
    assert len(calls) == 1


def test_worker_is_terminated_and_waited_on_controller_interrupt(monkeypatch):
    from experiments import gepa_one_round as run
    from types import SimpleNamespace
    import signal
    events = []
    proc = SimpleNamespace(pid=12345, poll=lambda:None,
                           wait=lambda **kwargs:events.append(('wait',kwargs)))
    monkeypatch.setattr(run.os,'killpg',lambda pid,sig:events.append(('kill',pid,sig)))
    with pytest.raises(KeyboardInterrupt):
        try:
            raise KeyboardInterrupt
        finally:
            run.terminate_child(proc)
    assert events == [('kill',12345,signal.SIGTERM),('wait',{'timeout':10})]


def test_nested_execution_errors_keep_budget_and_configuration_types():
    from experiments.gepa_one_round import exception_leaves
    budget = BudgetExceeded('synthetic')
    config = ValueError('PRIVATE_CONFIGURATION')
    group = ExceptionGroup('outer',[ExceptionGroup('inner',[budget,config])])
    assert exception_leaves(group) == [budget,config]


def test_resume_reuses_failed_execution_and_does_not_reset_budget(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from dataclasses import asdict
    from experiments import gepa_one_round as run
    from experiments.shared_budget import Budget
    import evaluation.scenario
    monkeypatch.setattr(evaluation.scenario,'load_scenario',lambda sid:SimpleNamespace(question='q'))
    rows=[]
    for sid in VAL+('31','1','10'):
        folder=tmp_path/'rollouts'/sid;folder.mkdir(parents=True)
        bound=BoundRollout(sid,run.digest('seed'),run.digest('q'),run.digest('a'),0,(0,0,0))
        child_row={'run_id':sid,'scenario_id':sid,'instruction_sha256':run.digest('seed'),'strict_pass':0}
        row={**child_row,'candidate':'seed','partition':'train' if sid in TRAIN else 'val'}
        run.save(folder/'result.json',{'bound':asdict(bound),'summary':child_row});rows.append(row)
    run.save(tmp_path/'results.json',rows)
    orphan=tmp_path/'rollouts'/'interrupted';orphan.mkdir()
    run.save(orphan/'result.json',{'fatal':'ExceptionGroup'})
    run.save(tmp_path/'reflection-input.private.json',{'training_feedback':[{'scenario_id':sid} for sid in ('31','1','10')]})
    budget=Budget.create(tmp_path/'budget.json')
    budget.settle(budget.reserve('reflection'),SimpleNamespace(prompt_tokens=100,completion_tokens=10))
    budget.settle(budget.reserve('rollout'),SimpleNamespace(prompt_tokens=100,completion_tokens=64000))
    before=budget.snapshot()
    cache,restored=run.restore_cache(SimpleNamespace(output=tmp_path),'seed','proposal')
    assert len(restored)==len(cache)==7
    assert cache[('31',run.digest('proposal'))].status=='agent_error'
    assert cache[('31',run.digest('proposal'))].score==0
    assert budget.snapshot()==before
    again,rows_again=run.restore_cache(SimpleNamespace(output=tmp_path),'seed','proposal')
    assert len(again)==len(rows_again)==7
