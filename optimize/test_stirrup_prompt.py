"""No-network integration tests against a local AssetOpsBench checkout."""

import os
from pathlib import Path
import subprocess

import pytest


@pytest.fixture
def assetops_python():
    root = os.environ.get('ASSETOPSBENCH_TEST_DIR')
    if not root or not (Path(root) / '.venv/bin/python').is_file():
        pytest.skip('Set ASSETOPSBENCH_TEST_DIR to an installed AssetOpsBench checkout')
    return Path(root) / '.venv/bin/python', Path(root)


def test_prompt_injection_at_actual_agent_constructor(assetops_python):
    python, repo = assetops_python
    project = Path(__file__).resolve().parent.parent
    script = r'''
import asyncio
import hashlib
from contextlib import nullcontext
from unittest.mock import patch
import stirrup
from agent.stirrup_agent import runner as original
from optimize.stirrup_prompt import injected_runner_class

class Captured(Exception):
    pass

def capture(**kwargs):
    assert kwargs['tools'] is tools
    assert kwargs['finish_tool'] is original.ASSETOPS_FINISH_TOOL
    seen.append(kwargs['system_prompt'])
    raise Captured()

tools = [object()]
seen = []
for code, backend, turns in [(True, 'docker', 30)]:
    kwargs = dict(code_enabled=code, code_backend=backend, max_turns=turns)
    base_runner = original.StirrupAgentRunner(**kwargs)
    base = base_runner._build_system_prompt()
    if (code, backend, turns) == (True, 'docker', 30):
        assert hashlib.sha256(base.encode()).hexdigest() == 'a2fd8bf9afb56148e2e850458f2148545b5e5c7951d6824c85dbaca5fd09b4ca'
    Runner = injected_runner_class()
    seed = Runner.seed_instruction()
    injected = Runner(instruction=seed, **kwargs)
    assert injected._build_system_prompt().encode() == base.encode()
    suffix = base[len(original.AGENT_SYSTEM_PROMPT.rstrip()):]
    changed = Runner(instruction='synthetic candidate', **kwargs)
    assert changed._build_system_prompt() == 'synthetic candidate' + suffix
    assert original.StirrupAgentRunner(**kwargs)._build_system_prompt() == base
    for instance, expected in [(injected, base), (changed, 'synthetic candidate' + suffix)]:
        with patch.object(original, 'agent_run_span', return_value=nullcontext(object())), \
             patch.object(instance, '_build_client', return_value=object()), \
             patch.object(instance, '_build_tools', return_value=tools), \
             patch.object(original, '_build_full_summary_logger', return_value=None), \
             patch.object(stirrup, 'Agent', side_effect=capture):
            try:
                asyncio.run(instance.run('synthetic question'))
            except Captured:
                pass
            else:
                raise AssertionError('Agent constructor not called')
        assert seen[-1].encode() == expected.encode()
with patch.object(original.StirrupAgentRunner, '_build_system_prompt', return_value='changed layout'):
    try:
        Runner(instruction='candidate')._build_system_prompt()
    except ValueError:
        pass
    else:
        raise AssertionError('unexpected prompt layout accepted')
try:
    Runner(instruction='', code_enabled=True)._build_system_prompt()
except ValueError:
    pass
else:
    raise AssertionError('empty instruction accepted')
print('actual Agent constructor received expected seed and candidate prompts')
'''
    env = {'PATH': os.environ.get('PATH', ''), 'PYTHONPATH': str(project),
           'HOME': os.environ.get('HOME', '')}
    result = subprocess.run([str(python), '-c', script], cwd=repo, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'received expected seed and candidate prompts' in result.stdout


def test_dspy_keeps_seed_instruction(assetops_python):
    import dspy

    python, repo = assetops_python
    project = Path(__file__).resolve().parent.parent
    env = {'PATH': os.environ.get('PATH', ''), 'PYTHONPATH': str(project),
           'HOME': os.environ.get('HOME', '')}
    result = subprocess.run(
        [str(python), '-c', 'from optimize.stirrup_prompt import injected_runner_class; '
         'print(injected_runner_class().seed_instruction(), end="")'],
        cwd=repo, env=env, capture_output=True, text=True, timeout=30, check=True,
    )
    signature = dspy.Signature('question -> answer', instructions=result.stdout)
    assert signature.instructions == result.stdout


def test_pinned_baseline_rejects_version_hash_and_configuration_drift(assetops_python):
    python, repo = assetops_python
    project = Path(__file__).resolve().parent.parent
    script = r'''
from unittest.mock import patch
from types import SimpleNamespace
from agent.stirrup_agent import runner as upstream
from optimize.stirrup_prompt import injected_runner_class
Runner = injected_runner_class()
runner = Runner(instruction=Runner.seed_instruction(), code_enabled=True, code_backend='docker', max_turns=30)
runner.verify_baseline()
with patch('optimize.stirrup_prompt.subprocess.run', return_value=SimpleNamespace(stdout='different\n', returncode=0)):
    try: runner.verify_baseline()
    except ValueError: pass
    else: raise AssertionError('unexpected source version accepted')
with patch('optimize.stirrup_prompt.subprocess.run', side_effect=[SimpleNamespace(stdout='566b9296a02fee21817665933ea1e5332f1371cd\n', returncode=0), SimpleNamespace(returncode=1)]):
    try: runner.verify_baseline()
    except ValueError: pass
    else: raise AssertionError('modified source accepted')
with patch.object(upstream.StirrupAgentRunner, '_build_system_prompt', return_value='changed prompt'):
    try: runner.verify_baseline()
    except ValueError: pass
    else: raise AssertionError('unexpected seed hash accepted')
for config in [dict(code_enabled=True, code_backend='local', max_turns=30),
               dict(code_enabled=True, code_backend='docker', max_turns=7),
               dict(code_enabled=False, code_backend='docker', max_turns=30)]:
    try: Runner(instruction=Runner.seed_instruction(), **config).verify_baseline()
    except ValueError: pass
    else: raise AssertionError('unexpected baseline configuration accepted')
'''
    env = {'PATH': os.environ.get('PATH', ''), 'PYTHONPATH': str(project),
           'HOME': os.environ.get('HOME', '')}
    result = subprocess.run([str(python), '-c', script], cwd=repo, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_inherited_tool_construction_and_synthetic_calls_match(assetops_python):
    python, repo = assetops_python
    project = Path(__file__).resolve().parent.parent
    script = r'''
import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch
import stirrup
from agent.stirrup_agent import runner as original
from optimize.stirrup_prompt import injected_runner_class

class FakeProvider:
    def __init__(self, name, log):
        self.name, self.log = name, log
    async def call(self, payload):
        self.log.append(('call', self.name, payload))
        return self.name + '-result'

async def exercise(cls, **kwargs):
    log = []
    code, handoff, mcp = [FakeProvider(name, log) for name in ('code', 'handoff', 'mcp')]
    class FakeAgent:
        def __init__(self, **config):
            self.tools = config['tools']
            assert self.tools == [code, handoff, mcp]
            assert config['finish_tool'] is original.ASSETOPS_FINISH_TOOL
            log.append(('agent', config['max_turns']))
        def session(self): return self
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def run(self, question):
            assert question == 'synthetic question'
            for tool in self.tools:
                await tool.call('synthetic payload')
            return {}, [], {}
    def build_code(instance):
        log.append(('construct', 'code'))
        return code
    def build_mcp(instance, *, exec_env=None):
        assert exec_env is code
        log.append(('construct', 'mcp', 'bridged'))
        return mcp
    def build_handoff(provider):
        assert provider is code
        log.append(('construct', 'handoff', 'same code provider'))
        return [handoff]
    instance = cls(code_enabled=True, code_backend='docker', max_turns=30, **kwargs)
    with patch.object(original.StirrupAgentRunner, '_build_code_provider', build_code), \
         patch.object(original.StirrupAgentRunner, '_build_mcp_provider', build_mcp), \
         patch.object(original, 'build_handoff_tools', build_handoff), \
         patch.object(original, 'agent_run_span', return_value=nullcontext(object())), \
         patch.object(instance, '_build_client', return_value=object()), \
         patch.object(original, '_build_full_summary_logger', return_value=None), \
         patch.object(original, 'build_trajectory', return_value=SimpleNamespace()), \
         patch.object(original, 'final_answer', return_value='synthetic answer'), \
         patch.object(original, 'persist_trajectory'), \
         patch.object(instance, '_annotate_span'), \
         patch.object(stirrup, 'Agent', FakeAgent):
        result = await instance.run('synthetic question')
    assert result.answer == 'synthetic answer'
    return log

Runner = injected_runner_class()
base = asyncio.run(exercise(original.StirrupAgentRunner))
seed = asyncio.run(exercise(Runner, instruction=Runner.seed_instruction()))
candidate = asyncio.run(exercise(Runner, instruction='synthetic candidate'))
assert seed == candidate == base
assert len([x for x in base if x[0] == 'call']) == 3
'''
    env = {'PATH': os.environ.get('PATH', ''), 'PYTHONPATH': str(project),
           'HOME': os.environ.get('HOME', '')}
    result = subprocess.run([str(python), '-c', script], cwd=repo, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
