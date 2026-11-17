"""Offline GEPA integration proof; no real model, tools, or scenario data."""

import json
import os
from pathlib import Path
import subprocess

import gepa
from optimize.bound_rollout import BoundRollout
from optimize.stirrup_gepa import StirrupGEPAAdapter
import pytest


PROJECT = Path(__file__).resolve().parent.parent
CANDIDATE = 'Synthetic optimized instruction: use the synthetic rule.'


@pytest.fixture
def local_runner(tmp_path):
    root = os.environ.get('ASSETOPSBENCH_TEST_DIR')
    if not root or not (Path(root) / '.venv/bin/python').is_file():
        pytest.skip('Set ASSETOPSBENCH_TEST_DIR to an installed AssetOpsBench checkout')
    python = Path(root) / '.venv/bin/python'
    private_dir = tmp_path / 'private'
    private_dir.mkdir(mode=0o700)
    env = {'PATH': os.environ.get('PATH', ''), 'PYTHONPATH': str(PROJECT),
           'HOME': os.environ.get('HOME', ''), 'GEPA_PRIVATE_OUT_DIR': str(private_dir)}
    script = r'''
import asyncio, json, sys, subprocess
from contextlib import nullcontext
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch
import stirrup
from stirrup.tools.code_backends.base import CommandResult, format_result
from agent.stirrup_agent import runner as upstream
from optimize.stirrup_prompt import injected_runner_class
from optimize.gepa_artifacts import save_candidate, load_candidate
from optimize import bound_rollout as binding
Runner = injected_runner_class()
payload = json.load(sys.stdin)
if payload.get('action') == 'save':
    save_candidate(payload['path'], payload['instruction'])
    print(json.dumps({'saved': True}))
    sys.exit(0)
if payload.get('action') == 'load':
    print(json.dumps({'instruction': load_candidate(payload['path'])}))
    sys.exit(0)
instruction = payload.get('instruction', Runner.seed_instruction())
question = payload.get('question', 'synthetic question')
runner = Runner(instruction=instruction, code_enabled=True, code_backend='docker', max_turns=30)
captured = {}
class FakeAgent:
    def __init__(self, **kw):
        captured['system_prompt'] = kw['system_prompt']
    def session(self): return self
    async def __aenter__(self): return self
    async def __aexit__(self, *args): pass
    async def run(self, question):
        if payload.get('action') == 'format_repair':
            assert 'actual script newlines' in instruction
            assert 'two consecutive' in instruction and 'final two turns' in instruction
            # Fixed synthetic responses model two malformed attempts, a changed
            # invocation with real newlines, then finish. This verifies transport
            # and bookkeeping, not that a real model will follow the policy.
            bad = "python - <<'PY'\\nprint(7)\\nPY"
            good = "python - <<'PY'\nprint(7)\nPY"
            history=[]
            for index,cmd in enumerate((bad,bad,good)):
                args=json.dumps({'cmd':cmd})
                decoded=json.loads(args)['cmd']
                result=subprocess.run(['/bin/bash','-c',decoded],capture_output=True,text=True,timeout=5)
                assert (result.returncode!=0) if index<2 else (result.returncode==0 and result.stdout.strip()=='7')
                call=SimpleNamespace(name='code_exec',arguments=args,tool_call_id=str(index))
                assistant=SimpleNamespace(role='assistant',content='',tool_calls=[call],token_usage=None)
                output=format_result(CommandResult(exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr)).content
                history.extend([assistant,SimpleNamespace(role='tool',tool_call_id=str(index),content=output)])
            finish=SimpleNamespace(name='finish',arguments='{"answer":"synthetic-correct"}',tool_call_id='finish')
            history.extend([SimpleNamespace(role='assistant',content='',tool_calls=[finish],token_usage=None),
                            SimpleNamespace(role='tool',tool_call_id='finish',content='done')])
            return SimpleNamespace(answer='synthetic-correct'),[history],{}
        answer = 'synthetic-correct' if instruction == 'Synthetic optimized instruction: use the synthetic rule.' else 'synthetic-incorrect'
        tool = SimpleNamespace(name='code_exec', arguments='{"cmd":"synthetic"}', tool_call_id='call-1')
        assistant = SimpleNamespace(role='assistant', content='synthetic step', tool_calls=[tool], token_usage=None)
        passed = answer == 'synthetic-correct'
        output = format_result(CommandResult(
            exit_code=0 if passed else 1,
            stdout='synthetic tool result' if passed else '',
            stderr='' if passed else "Traceback (most recent call last):\nPRIVATE_PATH\nNameError: name 'PRIVATE_VARIABLE' is not defined",
        )).content
        tool_result = SimpleNamespace(role='tool', tool_call_id='call-1', content=output)
        return SimpleNamespace(answer=answer), [[assistant, tool_result]], {}
with patch.object(upstream, 'agent_run_span', return_value=nullcontext(object())), \
     patch.object(runner, '_build_client', return_value=object()), \
     patch.object(runner, '_build_tools', return_value=[object()]), \
     patch.object(upstream, '_build_full_summary_logger', return_value=None), \
     patch.object(upstream, 'persist_trajectory'), \
     patch.object(runner, '_annotate_span'), \
     patch.object(stirrup, 'Agent', FakeAgent):
    def execute(question_text, candidate_text):
        assert candidate_text == instruction
        return asyncio.run(runner.run(question_text))
    def scorer(sid, answer):
        assert sid == payload['scenario_id']
        passed = answer == 'synthetic-correct'
        return {'official_passed': passed, 'matched_keys': 1, 'exact_value_matches': int(passed),
                'details': [{'gold_value': 'PRIVATE_GOLD', 'model_value': answer}],
                'rationale': 'PRIVATE_RATIONALE'}
    with patch.object(binding, 'load_scenario', return_value=SimpleNamespace(id=payload['scenario_id'], question=question)):
        bound = binding.run_bound(payload['scenario_id'], instruction, execute, scorer)
seed = Runner.seed_instruction()
base = upstream.StirrupAgentRunner(code_enabled=True, code_backend='docker', max_turns=30)._build_system_prompt()
assert captured['system_prompt'] == instruction + base[len(seed):]
print(json.dumps({'seed': seed, 'prompt': captured['system_prompt'], 'bound': asdict(bound)}))
'''
    def invoke(instruction=None, *, question='synthetic question', capture=False, partition='train', scenario_id='1', action=None, path=None):
        payload = {'question': question, 'capture': capture, 'partition': partition, 'scenario_id': scenario_id, 'action': action, 'path': str(path) if path else None}
        if instruction is not None:
            payload['instruction'] = instruction
        result = subprocess.run([str(python), '-c', script], cwd=root, env=env,
                                input=json.dumps(payload), capture_output=True,
                                text=True, timeout=30)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    invoke.private_dir = private_dir
    return invoke


def test_gepa_candidate_feedback_trajectory_and_reload_are_wired(local_runner, tmp_path):
    seed = local_runner()['seed']
    seen_prompts, seen_reflections = [], []
    def rollout(sid, instruction):
        question = 'synthetic training question' if sid == '1' else 'synthetic validation question'
        item = local_runner(instruction, question=question, scenario_id=sid)
        seen_prompts.append(item['prompt'])
        return BoundRollout(**item['bound'])

    def synthetic_proposer(candidate, reflective_dataset, components_to_update):
        seen_reflections.append(reflective_dataset)
        item = reflective_dataset['instruction'][0]
        assert item['scenario_id'] == '1'
        assert item['tool_counts'] == {'mcp': 0, 'code': 1, 'other': 0}
        assert item['error_categories'] == ['code_name_error', 'value_mismatch']
        assert item['feedback'] == 'The answer did not pass.'
        assert 'synthetic training question' not in json.dumps(item)
        assert 'synthetic tool result' not in json.dumps(item)
        assert 'PRIVATE_' not in json.dumps(reflective_dataset)
        assert item['score'] == 0.0
        return {'instruction': CANDIDATE}

    adapter = StirrupGEPAAdapter(rollout)
    result = gepa.optimize(
        seed_candidate={'instruction': seed},
        trainset=[{'question': 'synthetic training question', 'partition': 'train', 'scenario_id': '1'}],
        valset=[{'question': 'synthetic validation question', 'partition': 'val', 'scenario_id': '5'}],
        adapter=adapter, custom_candidate_proposer=synthetic_proposer,
        max_metric_calls=5, reflection_minibatch_size=1, seed=0,
        display_progress_bar=False, skip_perfect_score=True,
    )
    assert seen_reflections
    assert result.best_candidate == {'instruction': CANDIDATE}
    assert any(prompt.startswith(seed) for prompt in seen_prompts)
    assert any(prompt.startswith(CANDIDATE) for prompt in seen_prompts)
    path = local_runner.private_dir / 'synthetic_candidate.json'
    local_runner(result.best_candidate['instruction'], action='save', path=path)
    reloaded = local_runner(action='load', path=path)['instruction']
    fresh_adapter = StirrupGEPAAdapter(rollout)
    outcome = fresh_adapter.evaluate([{'question': 'synthetic validation question', 'partition': 'val', 'scenario_id': '5'}], {'instruction': reloaded})
    assert outcome.outputs == [{'scenario_id': '5', 'score': 1.0}]
    assert outcome.scores == [1.0]
    assert seen_prompts[-1].startswith(CANDIDATE)


def test_minimal_additions_newline_repair_and_finish_path(local_runner):
    from experiments.gepa_one_round import apply_reflection_edits
    from experiments.test_reflection_prompt import SHORT_EDITS
    seed=local_runner()['seed']
    candidate=apply_reflection_edits(seed,SHORT_EDITS)
    result=local_runner(candidate,action='format_repair')
    bound=BoundRollout(**result['bound'])
    assert bound.score==1
    assert bound.tool_counts==(0,3,1) or bound.tool_counts==[0,3,1]
    assert bound.error_categories==()
    assert result['prompt'].startswith(candidate)
    # Loading and constructing a candidate never changes the pinned seed.
    assert local_runner()['seed']==seed
