"""LM construction and token metering shared by all experiments."""

from __future__ import annotations

import asyncio
import os
import threading

import dspy
import httpx

_METER_LOCK = threading.Lock()


class MeteredLM(dspy.LM):
    """dspy.LM that keeps running call and token totals.

    `input_tokens` counts every prompt token, cached or not. `cache_read_tokens` and
    `cache_write_tokens` say how many of them were served from or written to the prompt
    cache (billed at about 0.1x and 1.25x of normal input on the Claude API)."""

    def __init__(self, *args, a3_context_cap: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.a3_context_cap = a3_context_cap
        self.calls = self.input_tokens = self.output_tokens = 0
        self.cache_read_tokens = self.cache_write_tokens = 0

    def _strip(self, kwargs: dict) -> dict:
        # Current Claude models reject sampling parameters; drop any passed per call.
        if self.model.startswith("anthropic/"):
            kwargs.pop("temperature", None)
            self.kwargs.pop("temperature", None)
        return kwargs

    def _a3_budget(self, prompt, messages, kwargs: dict) -> int:
        options = self.kwargs | kwargs
        extra = options.get("extra_body") or {}
        response = httpx.post(
            options["api_base"].removesuffix("/v1") + "/tokenize",
            headers={"Authorization": f"Bearer {options['api_key']}"},
            json={
                "model": self.model.removeprefix("openai/"),
                "messages": messages if messages is not None else [{"role": "user", "content": prompt}],
                "add_generation_prompt": True,
                "chat_template_kwargs": extra.get("chat_template_kwargs"),
            },
            timeout=30.0,
        )
        if response.status_code != 200:
            raise ValueError(f"A3 prompt tokenization failed with HTTP {response.status_code}")
        count = response.json()["count"]
        if type(count) is not int or not 0 <= count < 32256:
            raise ValueError("A3 prompt leaves no safe output budget")
        return min(options.get("max_tokens") or 12288, 12288, 32256 - count)

    def forward(self, prompt=None, messages=None, **kwargs):
        if self.a3_context_cap:
            kwargs["max_tokens"] = self._a3_budget(prompt, messages, kwargs)
        return super().forward(prompt=prompt, messages=messages, **self._strip(kwargs))

    async def aforward(self, prompt=None, messages=None, **kwargs):
        if self.a3_context_cap:
            kwargs["max_tokens"] = await asyncio.to_thread(self._a3_budget, prompt, messages, kwargs)
        return await super().aforward(prompt=prompt, messages=messages, **self._strip(kwargs))

    def update_history(self, entry):
        usage = entry.get("usage") or {}
        with _METER_LOCK:
            self.calls += 1
            self.input_tokens += usage.get("prompt_tokens") or 0
            self.output_tokens += usage.get("completion_tokens") or 0
            self.cache_read_tokens += _cache_read(usage)
            self.cache_write_tokens += usage.get("cache_creation_input_tokens") or 0
        super().update_history(entry)


def _cache_read(usage: dict) -> int:
    """Cached prompt tokens: Anthropic's own field, else the OpenAI-style details."""
    if usage.get("cache_read_input_tokens") is not None:
        return usage["cache_read_input_tokens"]
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        return details.get("cached_tokens") or 0
    return getattr(details, "cached_tokens", None) or 0


def make_lm(model_id: str, *, a3_context_cap: bool = False, vllm_single_attempt: bool = False, **kwargs) -> MeteredLM:
    """`tokenrouter/<model>` goes through TokenRouter; `anthropic/<model>` calls the Claude
    API directly with ANTHROPIC_API_KEY; anything else is a LiteLLM model string, e.g.
    `ollama_chat/granite4:micro` for a local Ollama model. `vllm/<served-name>` calls our own
    vLLM server at VLLM_BASE_URL (default http://localhost:8000/v1, the SSH tunnel to the GCP VM)."""
    retries = 10
    if (a3_context_cap or vllm_single_attempt) and not model_id.startswith("vllm/"):
        raise ValueError("A3 and single-attempt transport require a vLLM model")
    if model_id.startswith("tokenrouter/"):
        kwargs |= {"api_base": os.environ["TOKENROUTER_BASE_URL"], "api_key": os.environ["TOKENROUTER_API_KEY"]}
        model_id = "openai/" + model_id.removeprefix("tokenrouter/")
        if os.environ.get("LM_REASONING") == "off":  # set by harness/run.py --reasoning off
            # Router-side switch for thinking models (e.g. Qwen 3.5): no reasoning tokens at all.
            kwargs["extra_body"] = {**kwargs.get("extra_body", {}), "reasoning": {"enabled": False}}
    elif model_id.startswith("vllm/"):
        if vllm_single_attempt:
            retries = 0
            kwargs |= {"timeout": httpx.Timeout(read=3600.0, connect=10.0, write=30.0, pool=10.0),
                       "max_retries": 0}
        kwargs |= {"api_base": os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
                   "api_key": os.environ.get("VLLM_API_KEY", "EMPTY")}
        model_id = "openai/" + model_id.removeprefix("vllm/")
        if os.environ.get("LM_REASONING") == "off":
            # Qwen 3.x chat template switch: the server renders the prompt without thinking.
            kwargs["extra_body"] = {**kwargs.get("extra_body", {}),
                                    "chat_template_kwargs": {"enable_thinking": False}}
    elif model_id.startswith("anthropic/"):
        kwargs["api_key"] = os.environ["ANTHROPIC_API_KEY"]
        # Current Claude models reject sampling parameters (temperature returns a 400).
        kwargs.pop("temperature", None)
        # Cache the system message. With StaticFirstAdapter it holds the fixed MaintIE text,
        # so repeat calls of a predictor read ~10k tokens from cache instead of paying for them.
        kwargs.setdefault("cache_control_injection_points", [{"location": "message", "role": "system"}])
    # No cache, so reruns are real reruns rather than replays of earlier responses.
    # Retries back off on rate limits (TokenRouter allows 15 requests/minute).
    return MeteredLM(model_id, cache=False, num_retries=retries, a3_context_cap=a3_context_cap, **kwargs)
