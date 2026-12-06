import json
from unittest.mock import patch

import dspy
import httpx
import pytest
from dspy.utils.exceptions import LMError, LMTimeoutError
from openai._base_client import SyncAPIClient

from common.adapter import StaticFirstAdapter
from common.lm import make_lm
from profiling.question_metrics import QuestionMetrics


@pytest.mark.parametrize(("failure", "attempt_count", "delays"), [
    (httpx.ConnectError, 4, [0.5, 1.0, 2.0]),
    (httpx.ConnectTimeout, 1, []),
    (httpx.ReadError, 1, []),
    (httpx.WriteError, 1, []),
    (httpx.RemoteProtocolError, 1, []),
    (503, 1, []),
])
def test_single_attempt_connection_backoff_at_http_transport(monkeypatch, failure, attempt_count, delays):
    requests = []
    slept = []
    original_send = httpx.HTTPTransport.handle_request

    def send(self, request):
        if request.url.host != "127.0.0.1":
            return original_send(self, request)
        requests.append(request)
        if isinstance(failure, int):
            return httpx.Response(failure, json={"error": {"message": "synthetic"}})
        if len(requests) < 4:
            raise failure("synthetic", request=request)
        return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": "stop",
                                                     "message": {"role": "assistant", "content": "answer"}}]})

    monkeypatch.setenv("VLLM_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    monkeypatch.setattr("common.lm.sleep", slept.append)
    lm = make_lm("vllm/qwen3.5-9b", vllm_single_attempt=True)
    if failure is httpx.ConnectError:
        assert lm.forward(prompt="fixture").choices[0].message.content == "answer"
    else:
        # LiteLLM maps the precise HTTPX exception into its provider exception.
        with pytest.raises(LMError):
            lm.forward(prompt="fixture")
    assert len(requests) == attempt_count
    assert slept == delays


@pytest.mark.parametrize(("count", "budget"), [(100, 12288), (25000, 7256), (32256, None)])
def test_a3_uses_rendered_prompt_budget(monkeypatch, count, budget):
    monkeypatch.setenv("LM_REASONING", "off")
    monkeypatch.setenv("VLLM_BASE_URL", "http://127.0.0.1:1/v1")
    messages = [{"role": "system", "content": "fixture"}, {"role": "user", "content": "question"}]

    def tokenize(url, *, json, **_):
        assert url == "http://127.0.0.1:1/tokenize"
        assert json["messages"] == messages
        assert json["add_generation_prompt"] and json["chat_template_kwargs"] == {"enable_thinking": False}
        return httpx.Response(200, json={"count": count})

    monkeypatch.setattr(httpx, "post", tokenize)
    lm = make_lm("vllm/qwen3.5-9b", a3_context_cap=True, max_tokens=32000)
    with patch.object(dspy.LM, "forward", return_value=None) as forward:
        if budget is None:
            with pytest.raises(ValueError, match="no safe output budget"):
                lm.forward(messages=messages)
            forward.assert_not_called()
        else:
            lm.forward(messages=messages)
            assert forward.call_args.kwargs["max_tokens"] == budget


@pytest.mark.parametrize("a3", [False, True])
def test_vllm_dispatch_uses_one_attempt_and_expected_output_cap(monkeypatch, a3):
    monkeypatch.setenv("LM_REASONING", "off")
    monkeypatch.setenv("VLLM_BASE_URL", "http://127.0.0.1:1/v1")
    attempts = []

    def post(self, request, **_):
        assert self.max_retries == 0
        assert request.extensions["timeout"] == {"connect": 10.0, "read": 3600.0, "write": 30.0, "pool": 10.0}
        body = json.loads(request.content)
        assert body["max_tokens"] == (7256 if a3 else 32000)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        attempts.append(request)
        raise httpx.ReadTimeout("synthetic", request=request)

    def tokenize(url, **_):
        assert a3 and url == "http://127.0.0.1:1/tokenize"
        return httpx.Response(200, json={"count": 25000})

    monkeypatch.setattr(httpx, "post", tokenize)
    monkeypatch.setattr(SyncAPIClient, "_send_request", post)
    lm = make_lm("vllm/qwen3.5-9b", temperature=0, max_tokens=32000,
                 a3_context_cap=a3, vllm_single_attempt=True)
    observer = QuestionMetrics(lm)
    with dspy.context(lm=lm, adapter=StaticFirstAdapter(), callbacks=[observer]):
        with pytest.raises(LMTimeoutError):
            dspy.Predict("question -> answer")(question="fixture")
    assert len(attempts) == 1
    assert observer.client_timeouts == 1


@pytest.mark.parametrize(
    ("model_id", "base", "key", "body"),
    [
        ("vllm/qwen3.5-9b", "http://127.0.0.1:1/v1", "EMPTY",
         {"chat_template_kwargs": {"enable_thinking": False}}),
        ("tokenrouter/qwen/qwen3.5-9b", "https://example.invalid/v1", "fixture-key",
         {"reasoning": {"enabled": False}}),
    ],
)
def test_default_clients_preserve_legacy_transport(monkeypatch, model_id, base, key, body):
    monkeypatch.setenv("LM_REASONING", "off")
    monkeypatch.setenv("VLLM_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("VLLM_API_KEY", "EMPTY")
    monkeypatch.setenv("TOKENROUTER_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("TOKENROUTER_API_KEY", "fixture-key")

    lm = make_lm(model_id, temperature=0, max_tokens=32000)

    assert lm.model == "openai/" + model_id.split("/", 1)[1]
    assert lm.num_retries == 10
    assert lm.kwargs == {
        "temperature": 0, "max_tokens": 32000, "api_base": base, "api_key": key, "extra_body": body,
    }
    assert not lm.cache and not lm.a3_context_cap
