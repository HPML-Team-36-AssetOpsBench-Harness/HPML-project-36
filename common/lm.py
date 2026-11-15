"""LM construction and token metering shared by all experiments."""

from __future__ import annotations

import os
import threading

import dspy

from common import budget

_METER_LOCK = threading.Lock()


class MeteredLM(dspy.LM):
    """dspy.LM that keeps running call and token totals."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = self.input_tokens = self.output_tokens = 0

    def _strip(self, kwargs: dict) -> dict:
        # Current Claude models reject sampling parameters; drop any passed per call.
        if self.model.startswith("anthropic/"):
            kwargs.pop("temperature", None)
            self.kwargs.pop("temperature", None)
        return kwargs

    def forward(self, prompt=None, messages=None, **kwargs):
        remaining = budget.before_request(self.model)
        if remaining is not None:
            kwargs['timeout'] = min(float(kwargs.get('timeout', 600)), remaining)
        return super().forward(prompt=prompt, messages=messages, **self._strip(kwargs))

    async def aforward(self, prompt=None, messages=None, **kwargs):
        remaining = budget.before_request(self.model)
        if remaining is not None:
            kwargs['timeout'] = min(float(kwargs.get('timeout', 600)), remaining)
        return await super().aforward(prompt=prompt, messages=messages, **self._strip(kwargs))

    def update_history(self, entry):
        if budget.ACTIVE is not None:
            budget.ACTIVE.record_response(entry)
        usage = entry.get("usage") or {}
        with _METER_LOCK:
            self.calls += 1
            self.input_tokens += usage.get("prompt_tokens") or 0
            self.output_tokens += usage.get("completion_tokens") or 0
        super().update_history(entry)


def make_lm(model_id: str, **kwargs) -> MeteredLM:
    """`tokenrouter/<model>` goes through TokenRouter; `anthropic/<model>` calls the Claude
    API directly with ANTHROPIC_API_KEY; anything else is a LiteLLM model string, e.g.
    `ollama_chat/granite4:micro` for a local Ollama model."""
    if model_id.startswith("tokenrouter/"):
        kwargs |= {"api_base": os.environ["TOKENROUTER_BASE_URL"], "api_key": os.environ["TOKENROUTER_API_KEY"]}
        model_id = "openai/" + model_id.removeprefix("tokenrouter/")
    elif model_id.startswith("anthropic/"):
        kwargs["api_key"] = os.environ["ANTHROPIC_API_KEY"]
        # Current Claude models reject sampling parameters (temperature returns a 400).
        kwargs.pop("temperature", None)
    # No cache, so reruns are real reruns rather than replays of earlier responses.
    # Retries back off on rate limits (TokenRouter allows 15 requests/minute).
    retries = kwargs.pop('num_retries', 0 if budget.ACTIVE is not None else 10)
    if budget.ACTIVE is not None:
        kwargs.setdefault('timeout', 600)
    return MeteredLM(model_id, cache=False, num_retries=retries, **kwargs)
