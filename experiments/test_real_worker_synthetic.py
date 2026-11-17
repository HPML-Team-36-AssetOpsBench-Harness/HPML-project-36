"""Exercise the real worker with a fake SDK/session/scorer: no Docker or API."""
import json
import os
from pathlib import Path
import subprocess

import pytest


@pytest.mark.parametrize(('sid','mode'), [('1','normal'),('5','normal'),('1','output_limit'),('1','budget'),('1','config'),('1','api_config'),('1','qwen'),('5','qwen'),('1','qwen_usage'),('1','qwen_model')])
def test_real_worker_preserves_binding_budget_and_train_boundary(tmp_path, sid, mode):
    root = os.environ.get('ASSETOPSBENCH_TEST_DIR')
    if not root:
        pytest.skip('Set ASSETOPSBENCH_TEST_DIR')
    project = Path(__file__).resolve().parents[1]
    script = r'''
import json,sys
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import nullcontext
from unittest.mock import patch
import stirrup
import openai,httpx
from agent.stirrup_agent import runner as upstream
from stirrup.tools.code_backends.base import CommandResult,format_result
from experiments.gepa_one_round import child_rollout,baseline_description
from experiments.shared_budget import Budget,MODEL
from experiments.shared_budget import BudgetExceeded
from experiments.api_config import APIConfig
from stirrup.core.exceptions import OutputTokenLimitError
from optimize.bound_rollout import BoundRollout
root=Path(sys.argv[1]);sid=sys.argv[2];mode=sys.argv[3]
(root/'rollouts/run/workspace').mkdir(parents=True)
qwen=mode.startswith('qwen')
cfg=APIConfig.from_dict(dict(provider='tokenrouter',base_url='https://router.example/v1',
    model='qwen/qwen3.8-max',response_models=['test-qwen'],input_per_million='1',
    output_per_million='2',max_input_tokens=100000,max_output_tokens=64000,
    pricing_source='SYNTHETIC ONLY')) if qwen else None
budget=Budget.create(root/'budget.json',api_config=cfg)
model=cfg.model if qwen else MODEL
async def fake_create(**kwargs):
    assert kwargs['model']==model
    return NS(model='wrong' if mode=='qwen_model' else 'test-qwen',
              usage=None if mode=='qwen_usage' else NS(prompt_tokens=100,completion_tokens=20))
class FakeClient:
    def __init__(self,**kwargs):
        assert kwargs['model']==model and kwargs['max_retries']==0
        assert kwargs['base_url']==('https://router.example/v1' if qwen else 'https://api.openai.com/v1')
        self._client=NS(chat=NS(completions=NS(create=fake_create)))
class Agent:
    def __init__(self,**kwargs):self.client=kwargs['client']
    def session(self):return self
    async def __aenter__(self):return self
    async def __aexit__(self,*args):pass
    async def run(self,question):
        await self.client._client.chat.completions.create(model=model)
        if mode=='output_limit':
            raise ExceptionGroup('synthetic',[OutputTokenLimitError(model_slug=MODEL,max_tokens=64000,provider_reason='length')])
        if mode=='budget':raise ExceptionGroup('synthetic',[BudgetExceeded('synthetic')])
        if mode=='config':raise ExceptionGroup('synthetic',[ValueError('PRIVATE_CONFIG')])
        if mode=='api_config':raise ExceptionGroup('synthetic',[openai.APIError('PRIVATE_CONFIG',request=httpx.Request('POST','https://api.openai.com'),body=None)])
        call=NS(name='code_exec',arguments='{"cmd":"PRIVATE_CODE"}',tool_call_id='call')
        assistant=NS(role='assistant',content='PRIVATE_STEP',tool_calls=[call],token_usage=None)
        output=format_result(CommandResult(exit_code=1,stdout='',stderr='Traceback (most recent call last):\nNameError: PRIVATE_VARIABLE')).content
        tool=NS(role='tool',tool_call_id='call',content=output)
        return NS(answer='PRIVATE_ANSWER'),[[assistant,tool]],{}
scenario=NS(id=sid,question='PRIVATE_QUESTION',ground_truth='PRIVATE_GOLD')
score={'official_passed':False,'official_score':0,'official_scorer':'static_json',
       'matched_keys':1,'exact_value_matches':0,'gold_value':'PRIVATE_GOLD'}
args=NS(output=root,sid=sid,run_id='run')
with patch.object(upstream,'agent_run_span',return_value=nullcontext(object())), \
     patch('socket.socket.connect',side_effect=AssertionError('offline test forbids network')), \
     patch.object(upstream.StirrupAgentRunner,'_build_tools',return_value=[]), \
     patch.object(upstream.StirrupAgentRunner,'_annotate_span'), \
     patch.object(upstream,'_build_full_summary_logger',return_value=None), \
     patch.object(upstream,'persist_trajectory'), \
     patch('stirrup.clients.chat_completions_client.ChatCompletionsClient',FakeClient), \
     patch('evaluation.scenario.load_scenario',return_value=scenario), \
     patch('optimize.bound_rollout.load_scenario',return_value=scenario), \
     patch('evaluation.aob_scorer.official_scores',return_value=[score]) as scorer, \
     patch.object(stirrup,'Agent',Agent):
    seed=baseline_description()['instruction']
    try:
        child_rollout(args,{'api_key':'synthetic-key-never-used','instruction':seed})
    except BudgetExceeded:
        assert mode=='budget'
        print('synthetic worker passed');sys.exit(0)
    except ExceptionGroup:
        assert mode in ('config','api_config')
        print('synthetic worker passed');sys.exit(0)
    except ValueError:
        assert mode in ('qwen_usage','qwen_model')
        assert not scorer.called
        assert not (root/'rollouts/run/prediction.private.json').exists()
        assert budget.snapshot()['requests'][0]['status']=='reserved'
        print('synthetic worker passed');sys.exit(0)
item=json.loads((root/'rollouts/run/result.json').read_text())
record=BoundRollout(**item['bound'])
assert item['summary']['scenario_id']==sid
assert item['summary']['run_id']=='run'
assert len(budget.snapshot()['requests'])==1
assert budget.snapshot()['requests'][0]['stage']=='rollout'
if sid=='1':
    feedback=record.training_feedback()
    assert feedback['error_categories']==(['code_name_error','value_mismatch'] if mode in ('normal','qwen') else [])
    if mode=='output_limit':assert record.status=='agent_error' and record.score==0
    assert 'PRIVATE_' not in json.dumps(feedback)
else:
    assert record.error_categories==()
    try:record.training_feedback()
    except ValueError:pass
    else:raise AssertionError('validation leaked')
print('synthetic worker passed')
'''
    env = {'PATH':os.environ.get('PATH',''), 'HOME':os.environ.get('HOME',''), 'PYTHONPATH':str(project)}
    proc = subprocess.run([str(Path(root)/'.venv/bin/python'),'-c',script,str(tmp_path),sid,mode],
                          cwd=root,env=env,text=True,capture_output=True,timeout=30)
    assert proc.returncode==0, proc.stderr
    assert proc.stdout.strip()=='synthetic worker passed'
