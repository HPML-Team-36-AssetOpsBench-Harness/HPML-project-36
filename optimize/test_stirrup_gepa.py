import hashlib
import pytest

from optimize.bound_rollout import BoundRollout
from optimize.stirrup_gepa import StirrupGEPAAdapter


def test_adapter_uses_bound_score_and_blocks_validation_reflection():
    calls = []
    def rollout(sid, instruction):
        calls.append((sid, instruction))
        return BoundRollout(sid, hashlib.sha256(instruction.encode()).hexdigest(), 'question-hash', 'answer-hash', 1.0, (0, 1, 0))
    adapter = StirrupGEPAAdapter(rollout)
    evaluated = adapter.evaluate([{'scenario_id': '1'}], {'instruction': 'candidate'}, True)
    assert evaluated.scores == [1.0]
    assert calls == [('1', 'candidate')]
    assert adapter.make_reflective_dataset({}, evaluated, ['instruction'])['instruction'][0]['scenario_id'] == '1'
    validation = adapter.evaluate([{'scenario_id': '5'}], {'instruction': 'candidate'}, True)
    with pytest.raises(ValueError):
        adapter.make_reflective_dataset({}, validation, ['instruction'])


def test_adapter_rejects_wrong_rollout_id():
    adapter = StirrupGEPAAdapter(lambda *args: BoundRollout('5', 'p', 'q', 'a', 0.0, (0, 0, 0)))
    with pytest.raises(ValueError, match='ID'):
        adapter.evaluate([{'scenario_id': '1'}], {'instruction': 'candidate'})


def test_adapter_rejects_stale_prompt_for_same_scenario():
    adapter = StirrupGEPAAdapter(lambda *args: BoundRollout('1', 'old-prompt-hash', 'q', 'a', 0.0, (0, 0, 0)))
    with pytest.raises(ValueError, match='instruction hash'):
        adapter.evaluate([{'scenario_id': '1'}], {'instruction': 'new candidate'})


def test_mixed_batch_cannot_send_validation_tags_to_reflection():
    def rollout(sid, instruction):
        return BoundRollout(sid, hashlib.sha256(instruction.encode()).hexdigest(),
            'q', 'a', 0.0, (0, 1, 0), error_categories=('code_name_error',))
    adapter = StirrupGEPAAdapter(rollout)
    # Caller-provided partition labels cannot override frozen split membership.
    batch = adapter.evaluate([{'scenario_id': '1'}, {'scenario_id': '5', 'partition': 'train'}],
                             {'instruction': 'candidate'}, capture_traces=True)
    assert batch.scores == [0.0, 0.0]  # validation evaluation remains supported
    with pytest.raises(ValueError, match='Only training'):
        adapter.make_reflective_dataset({}, batch, ['instruction'])


def test_failed_attempts_remain_in_gepa_denominator(monkeypatch):
    from types import SimpleNamespace
    from optimize import bound_rollout
    monkeypatch.setattr(bound_rollout, 'load_scenario', lambda sid: SimpleNamespace(id=sid, question=sid))
    def execute(question, instruction):
        if question == '1': raise TimeoutError()
        if question == '4': raise bound_rollout.RolloutExecutionError()
        return SimpleNamespace(question=question, answer='' if question == '8' else '2',
                               trajectory=SimpleNamespace(turns=[]))
    def rollout(sid, instruction):
        return bound_rollout.run_bound(sid, instruction, execute, lambda *args: {'official_passed': True})
    scored = StirrupGEPAAdapter(rollout).evaluate(
        [{'scenario_id': sid} for sid in ['1','4','8','10']], {'instruction': 'candidate'})
    assert scored.scores == [0.0, 0.0, 0.0, 1.0]
    assert len(scored.outputs) == 4
    assert sum(scored.scores) / len(scored.scores) == 0.25
