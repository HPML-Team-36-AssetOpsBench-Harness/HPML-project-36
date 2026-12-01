"""Offline tests for prompt caching: prompt layout, LM settings, token metering, and the
request LiteLLM actually sends (checked against a local fake server, no API call)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import dspy
import litellm

from common.adapter import MOVED, StaticFirstAdapter
from common.lm import make_lm
from harness.label_once import WriteCountingCode
from harness.tagging import TagNotes

REFERENCE = "REFERENCE-TEXT " * 50
GUIDELINES = "GUIDELINES-TEXT " * 50


def _inputs(question: str) -> dict:
    return {"question": question, "reference": REFERENCE, "guidelines": GUIDELINES,
            "data_description": "rows", "term_tags": "terms", "previous_error": ""}


def test_fixed_inputs_move_to_system_message():
    messages = StaticFirstAdapter().format(WriteCountingCode, [], _inputs("How many pumps?"))
    system, user = messages[0]["content"], messages[-1]["content"]
    assert REFERENCE in system and GUIDELINES in system
    assert REFERENCE not in user and GUIDELINES not in user
    assert "How many pumps?" in user and MOVED in user


def test_system_message_is_identical_across_questions():
    a = StaticFirstAdapter().format(WriteCountingCode, [], _inputs("How many pumps?"))
    b = StaticFirstAdapter().format(WriteCountingCode, [], _inputs("How many engines failed?"))
    assert a[0] == b[0]
    assert a[-1] != b[-1]


def test_tagger_layout_moves_fixed_inputs_too():
    messages = StaticFirstAdapter().format(
        TagNotes, [], {"reference": REFERENCE, "guidelines": GUIDELINES, "notes": "1\tpump leaking"})
    assert REFERENCE in messages[0]["content"] and "pump leaking" in messages[-1]["content"]


def test_signature_without_fixed_inputs_is_unchanged():
    sig = dspy.Signature("question -> answer")
    assert StaticFirstAdapter().format(sig, [], {"question": "q"}) == dspy.ChatAdapter().format(sig, [], {"question": "q"})


def test_make_lm_marks_system_message_only_for_anthropic(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("TOKENROUTER_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("TOKENROUTER_BASE_URL", "http://127.0.0.1:9")
    claude = make_lm("anthropic/claude-sonnet-5", temperature=1.0, max_tokens=100)
    assert claude.kwargs["cache_control_injection_points"] == [{"location": "message", "role": "system"}]
    assert claude.kwargs.get("temperature") is None  # DSPy keeps the key; MeteredLM drops it per call
    other = make_lm("tokenrouter/openai/gpt-5.4-mini", max_tokens=16000)
    assert "cache_control_injection_points" not in other.kwargs


def test_meter_counts_cache_tokens(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-real-key")
    lm = make_lm("anthropic/claude-sonnet-5", max_tokens=100)
    lm.update_history({"usage": {"prompt_tokens": 12000, "completion_tokens": 300,
                                 "cache_read_input_tokens": 10000, "cache_creation_input_tokens": 0}})
    lm.update_history({"usage": {"prompt_tokens": 500, "completion_tokens": 20,
                                 "prompt_tokens_details": {"cached_tokens": 400}}})
    assert (lm.calls, lm.input_tokens, lm.output_tokens) == (2, 12500, 320)
    assert (lm.cache_read_tokens, lm.cache_write_tokens) == (10400, 0)


class _FakeAnthropic(BaseHTTPRequestHandler):
    bodies: list[dict] = []

    def do_POST(self):  # noqa: N802 - http.server API
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeAnthropic.bodies.append(body)
        reply = {"id": "msg_test", "type": "message", "role": "assistant", "model": body["model"],
                 "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "stop_sequence": None,
                 "usage": {"input_tokens": 50, "output_tokens": 2,
                           "cache_creation_input_tokens": 0, "cache_read_input_tokens": 9000}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


def test_litellm_sends_cache_control_on_system_and_reports_cache_reads():
    server = HTTPServer(("127.0.0.1", 0), _FakeAnthropic)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        messages = StaticFirstAdapter().format(WriteCountingCode, [], _inputs("How many pumps?"))
        response = litellm.completion(
            model="anthropic/claude-sonnet-5", messages=messages, max_tokens=100,
            api_base=f"http://127.0.0.1:{server.server_port}", api_key="test-not-a-real-key",
            cache_control_injection_points=[{"location": "message", "role": "system"}])
    finally:
        server.shutdown()
    system = _FakeAnthropic.bodies[-1]["system"]
    assert isinstance(system, list) and system[-1].get("cache_control", {}).get("type") == "ephemeral"
    assert REFERENCE in system[-1]["text"]
    usage = dict(response.usage)
    assert usage.get("cache_read_input_tokens") == 9000


def test_make_lm_reasoning_off_for_tokenrouter(monkeypatch):
    from common.lm import make_lm
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-not-a-real-key")

    monkeypatch.setenv("TOKENROUTER_API_KEY", "test-not-a-real-key")
    monkeypatch.setenv("TOKENROUTER_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("LM_REASONING", raising=False)
    assert "extra_body" not in make_lm("tokenrouter/qwen/qwen3.5-9b", max_tokens=16000).kwargs
    monkeypatch.setenv("LM_REASONING", "off")
    lm = make_lm("tokenrouter/qwen/qwen3.5-9b", max_tokens=16000)
    assert lm.kwargs["extra_body"] == {"reasoning": {"enabled": False}}
    assert "extra_body" not in make_lm("anthropic/claude-sonnet-5", max_tokens=16000).kwargs


def test_make_lm_vllm_route_and_thinking_off(monkeypatch):
    from common.lm import make_lm

    monkeypatch.delenv("VLLM_BASE_URL", raising=False)
    monkeypatch.delenv("LM_REASONING", raising=False)
    lm = make_lm("vllm/qwen3.5-9b", max_tokens=16000)
    assert lm.model == "openai/qwen3.5-9b"
    assert lm.kwargs["api_base"] == "http://localhost:8000/v1"
    assert "extra_body" not in lm.kwargs
    monkeypatch.setenv("LM_REASONING", "off")
    lm = make_lm("vllm/qwen3.5-9b", max_tokens=16000)
    assert lm.kwargs["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_make_lm_vllm_repetition_stop_is_opt_in(monkeypatch):
    from common.lm import make_lm

    monkeypatch.setenv("LM_REASONING", "off")
    monkeypatch.delenv("VLLM_REPETITION_STOP", raising=False)
    assert "repetition_detection" not in make_lm("vllm/qwen3.5-9b", max_tokens=8000).kwargs["extra_body"]
    monkeypatch.setenv("VLLM_REPETITION_STOP", "8-512:6")
    body = make_lm("vllm/qwen3.5-9b", max_tokens=8000).kwargs["extra_body"]
    assert body["repetition_detection"] == {"max_pattern_size": 512, "min_pattern_size": 8, "min_count": 6}
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
