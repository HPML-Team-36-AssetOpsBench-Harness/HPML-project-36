"""CPU fixtures for probe request IDs and the forced-preemption boundary."""

import importlib.util
import sys
from collections import deque
from pathlib import Path
from time import monotonic
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def probe(monkeypatch):
    class Scheduler:
        def schedule(self):
            assert not self.running and not self.waiting
            return SimpleNamespace(
                preempted_req_ids=set(), num_scheduled_tokens={}, scheduled_spec_decode_tokens={},
                scheduled_cached_reqs=SimpleNamespace(resumed_req_ids=set()),
            )

        def _preempt_request(self, request, timestamp):
            request.num_preemptions += 1
            self.waiting.prepend_request(request)

    vllm = ModuleType("vllm")
    vllm.LLM = None
    vllm.SamplingParams = SimpleNamespace
    scheduler = ModuleType("vllm.v1.core.sched.scheduler")
    scheduler.Scheduler = Scheduler
    monkeypatch.setitem(sys.modules, vllm.__name__, vllm)
    monkeypatch.setitem(sys.modules, scheduler.__name__, scheduler)
    path = Path(__file__).resolve().parents[1] / "serving/vm/wave3_probe.py"
    spec = importlib.util.spec_from_file_location("wave3_probe_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_probe_matches_external_request_id(probe, monkeypatch):
    monkeypatch.setattr(probe, "STEPS", 1)

    class Engine:
        def add_request(self, name, prompt, params):
            assert name == "pure-target"
            return "pure-target-internal"

        def has_unfinished_requests(self):
            return not getattr(self, "done", False)

        def step(self):
            self.done = True
            output = SimpleNamespace(token_ids=[1], logprobs=[{
                0: SimpleNamespace(logprob=-2.0), 1: SimpleNamespace(logprob=2.0),
            }])
            return [SimpleNamespace(request_id="pure-target", outputs=[output])]

    assert probe.collect(Engine(), [0], "pure", monotonic() + 5)["shape"] == (1, 2)


def test_forced_preemption_holds_request_until_next_schedule(probe, tmp_path, monkeypatch):
    class Waiting(deque):
        prepend_request = deque.appendleft
        remove_request = deque.remove

    monkeypatch.setenv("WAVE3_SCHEDULER_TRACE", str(tmp_path / "trace.jsonl"))
    scheduler = probe.ProbeScheduler()
    target = SimpleNamespace(request_id="replay-target-internal", num_output_tokens=4, num_preemptions=0)
    scheduler.running = [target]
    scheduler.waiting = Waiting()
    output = scheduler.schedule()
    assert output.preempted_req_ids == {target.request_id}
    assert scheduler.waiting.popleft() is target
    assert target.num_preemptions == 1
