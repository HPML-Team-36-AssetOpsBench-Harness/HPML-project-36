"""LM construction and token metering shared by all experiments."""

from __future__ import annotations

import os
import threading

import dspy

_METER_LOCK = threading.Lock()


class MeteredLM(dspy.LM):
    """dspy.LM that keeps running call and token totals.

    `input_tokens` counts every prompt token, cached or not. `cache_read_tokens` and
    `cache_write_tokens` say how many of them were served from or written to the prompt
    cache (billed at about 0.1x and 1.25x of normal input on the Claude API)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = self.input_tokens = self.output_tokens = 0
        self.cache_read_tokens = self.cache_write_tokens = 0

    def _strip(self, kwargs: dict) -> dict:
        # Current Claude models reject sampling parameters; drop any passed per call.
        if self.model.startswith("anthropic/"):
            kwargs.pop("temperature", None)
            self.kwargs.pop("temperature", None)
        return kwargs

    def forward(self, prompt=None, messages=None, **kwargs):
        return super().forward(prompt=prompt, messages=messages, **self._strip(kwargs))

    async def aforward(self, prompt=None, messages=None, **kwargs):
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


def make_lm(model_id: str, **kwargs) -> MeteredLM:
    """`tokenrouter/<model>` goes through TokenRouter; `anthropic/<model>` calls the Claude
    API directly with ANTHROPIC_API_KEY; anything else is a LiteLLM model string, e.g.
    `ollama_chat/granite4:micro` for a local Ollama model. `vllm/<served-name>` calls our own
    vLLM server at VLLM_BASE_URL (default http://localhost:8000/v1, the SSH tunnel to the GCP VM)."""
    if model_id.startswith("tokenrouter/"):
        kwargs |= {"api_base": os.environ["TOKENROUTER_BASE_URL"], "api_key": os.environ["TOKENROUTER_API_KEY"]}
        model_id = "openai/" + model_id.removeprefix("tokenrouter/")
        if os.environ.get("LM_REASONING") == "off":  # set by harness/run.py --reasoning off
            # Router-side switch for thinking models (e.g. Qwen 3.5): no reasoning tokens at all.
            kwargs["extra_body"] = {**kwargs.get("extra_body", {}), "reasoning": {"enabled": False}}
    elif model_id.startswith("vllm/"):
        kwargs |= {"api_base": os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
                   "api_key": os.environ.get("VLLM_API_KEY", "EMPTY")}
        model_id = "openai/" + model_id.removeprefix("vllm/")
        if os.environ.get("LM_REASONING") == "off":
            # Qwen 3.x chat template switch: the server renders the prompt without thinking.
            kwargs["extra_body"] = {**kwargs.get("extra_body", {}),
                                    "chat_template_kwargs": {"enable_thinking": False}}
        if spec := os.environ.get("VLLM_REPETITION_STOP"):
            # Early stop for looping generations (vLLM's n-gram repetition detection, finish_reason
            # "repetition"). Format "<min>-<max>:<repeats>" in tokens, e.g. "8-512:6": stop when a pattern
            # of 8 to 512 tokens repeats 6 times in a row. Greedy decoding with thinking off sometimes
            # loops until max_tokens, and those calls dominated batch time on the L4.
            sizes, count = spec.split(":")
            low, high = (int(part) for part in sizes.split("-"))
            kwargs["extra_body"] = {**kwargs.get("extra_body", {}), "repetition_detection": {
                "max_pattern_size": high, "min_pattern_size": low, "min_count": int(count)}}
    elif model_id.startswith("anthropic/"):
        kwargs["api_key"] = os.environ["ANTHROPIC_API_KEY"]
        # Current Claude models reject sampling parameters (temperature returns a 400).
        kwargs.pop("temperature", None)
        # Cache the system message. With StaticFirstAdapter it holds the fixed MaintIE text,
        # so repeat calls of a predictor read ~10k tokens from cache instead of paying for them.
        kwargs.setdefault("cache_control_injection_points", [{"location": "message", "role": "system"}])
    # No cache, so reruns are real reruns rather than replays of earlier responses.
    # Retries back off on rate limits (TokenRouter allows 15 requests/minute).
    return MeteredLM(model_id, cache=False, num_retries=10, **kwargs)
