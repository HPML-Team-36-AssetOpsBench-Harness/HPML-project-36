from decimal import Decimal
import json
import shutil
from types import SimpleNamespace

import pytest

from experiments.gepa_one_round import previous_upper_bound
from experiments.shared_budget import Budget, BudgetExceeded

PILOTS = ('openai-train3-2026-11-16T21-01-44-539Z', 'openai-train3-2026-11-16T21-05-19-303Z')


@pytest.fixture
def history(tmp_path):
    for name in PILOTS:
        folder=tmp_path/name;folder.mkdir()
        (folder/'attempts.jsonl').write_text('')
        (folder/'usage.jsonl').write_text('')
    return tmp_path


def finished_round(parent,name,prior='0',*,pending=False):
    folder=parent/('gepa-one-round-'+name);folder.mkdir()
    budget=Budget.create(folder/'budget.json',prior_upper=prior)
    ticket=budget.reserve('rollout')
    if not pending:
        budget.settle(ticket,SimpleNamespace(prompt_tokens=1000,completion_tokens=100))
    (folder/'summary.json').write_text(json.dumps({'status':'interrupted' if pending else 'completed'}))
    return budget


def test_all_rounds_count_own_spend_once_not_their_prior_headers(history):
    first=history/PILOTS[0]
    (first/'attempts.jsonl').write_text('{}\n')
    (first/'usage.jsonl').write_text('{"status":"error"}\n')
    b1=finished_round(history,'one','0.0712')
    assert previous_upper_bound(history)==Decimal('0.07129')
    b2=finished_round(history,'two',str(previous_upper_bound(history)))
    before=[b.path.read_bytes() for b in (b1,b2)]
    for _ in range(3):
        assert previous_upper_bound(history)==Decimal('0.07138')
    assert before==[b.path.read_bytes() for b in (b1,b2)]
    with pytest.raises(FileExistsError):
        Budget.create(b1.path)


def test_pending_request_survives_carry_and_reopen(history):
    b1=finished_round(history,'one',pending=True)
    prior=previous_upper_bound(history)
    assert prior==Decimal('0.0712')
    folder=history/'gepa-one-round-two';folder.mkdir()
    b2=Budget.create(folder/'budget.json',prior_upper=str(prior))
    assert Budget(b2.path).snapshot()['prior_upper_usd']=='0.0712'
    assert Budget(b1.path).snapshot()['charged_upper_usd']=='0.0712'


def test_copied_round_is_not_charged_twice_and_conflicting_copy_stops(history):
    budget=finished_round(history,'one')
    duplicate=history/'gepa-one-round-backup'
    shutil.copytree(budget.path.parent,duplicate)
    assert previous_upper_bound(history)==Decimal('0.00009')
    changed=json.loads((duplicate/'budget.json').read_text());changed['requests']=[]
    (duplicate/'budget.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='Conflicting'):
        previous_upper_bound(history)


def test_legacy_ledger_without_round_id_is_counted_once(history):
    budget=finished_round(history,'one')
    data=json.loads(budget.path.read_text());data.pop('round_id',None)
    budget.path.write_text(json.dumps(data))
    shutil.copytree(budget.path.parent,history/'gepa-one-round-backup')
    assert previous_upper_bound(history)==Decimal('0.00009')


@pytest.mark.parametrize('broken', ['missing_budget','missing_summary','invalid_json','negative_charge','missing_usage'])
def test_incomplete_or_corrupt_history_fails_closed(history,broken):
    budget=finished_round(history,'one')
    if broken=='missing_budget':budget.path.unlink()
    elif broken=='missing_summary':(budget.path.parent/'summary.json').unlink()
    elif broken=='invalid_json':budget.path.write_text('{')
    else:
        data=json.loads(budget.path.read_text())
        if broken=='negative_charge':data['requests'][0]['upper_usd']='-1'
        else:data['requests'][0].pop('output_tokens')
        budget.path.write_text(json.dumps(data))
    with pytest.raises((ValueError,FileNotFoundError)):
        previous_upper_bound(history)


def test_actual_two_and_twenty_dollar_boundaries_across_rounds(history):
    prior=Decimal('0')
    for index in range(10):
        folder=history/f'gepa-one-round-{index}';folder.mkdir()
        budget=Budget.create(folder/'budget.json',prior_upper=str(prior))
        for _ in range(28):budget.reserve('rollout')
        with pytest.raises(BudgetExceeded):budget.reserve('reflection')
        (folder/'summary.json').write_text('{"status":"interrupted"}')
        prior=previous_upper_bound(history)
    assert prior==Decimal('19.9360')
    folder=history/'gepa-one-round-last';folder.mkdir()
    budget=Budget.create(folder/'budget.json',prior_upper=str(prior))
    with pytest.raises(BudgetExceeded):budget.reserve('reflection')
    assert budget.snapshot()['requests']==[]


def test_surviving_prior_header_detects_missing_earlier_round(history):
    first=finished_round(history,'one')
    finished_round(history,'two','0.00009')
    shutil.rmtree(first.path.parent)
    with pytest.raises(ValueError,match='missing or has decreased'):
        previous_upper_bound(history)


def test_history_floor_detects_removed_latest_round(history):
    budget=finished_round(history,'one')
    assert previous_upper_bound(history)==Decimal('0.00009')
    shutil.rmtree(budget.path.parent)
    with pytest.raises(ValueError,match='missing or has decreased'):
        previous_upper_bound(history)


def test_resuming_old_round_includes_later_spend_without_counting_itself(history):
    first=finished_round(history,'one')
    second=finished_round(history,'two','0.00009')
    prior=previous_upper_bound(history,exclude_round=first.path.parent)
    assert prior==Decimal('0.00009')
    first.carry_prior(prior)
    assert first.snapshot()['cumulative_upper_usd']=='0.00018'
    assert previous_upper_bound(history)==Decimal('0.00018')
    assert previous_upper_bound(history,exclude_round=second.path.parent)==Decimal('0.00009')
    with pytest.raises(ValueError,match='cannot decrease'):
        first.carry_prior(Decimal('0'))


def test_running_resume_is_not_accepted_as_terminal_history(history):
    budget=finished_round(history,'one')
    previous_upper_bound(history)
    (budget.path.parent/'summary.json').write_text('{"status":"running"}')
    with pytest.raises(ValueError,match='not terminal'):
        previous_upper_bound(history)


def test_controller_rejects_untracked_output_name(history):
    from experiments.gepa_one_round import controller
    with pytest.raises(ValueError,match='prefix'):
        controller(SimpleNamespace(output=history/'round2'),{})


def test_controllers_are_serialized_and_interrupt_releases_lock(history,monkeypatch):
    from experiments import gepa_one_round as run
    from experiments.shared_budget import experiment_lock
    def fake_controller(*args):
        with pytest.raises(RuntimeError,match='active'):
            with experiment_lock(history):pytest.fail('must not enter')
        raise KeyboardInterrupt
    monkeypatch.setattr(run,'_controller',fake_controller)
    with pytest.raises(KeyboardInterrupt):
        run.controller(SimpleNamespace(output=history/'gepa-one-round-new'),{})
    with experiment_lock(history):pass
