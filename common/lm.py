"""LM construction and token metering shared by all experiments."""

from __future__ import annotations

import asyncio
import os
import threading
from time import sleep
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import dspy
import httpx
from openai import AsyncOpenAI, OpenAI

_METER_LOCK = threading.Lock()
A3_CONTEXT_LIMIT = 32256
A5_EXPLORE_CAP = 3072
A5_FINAL_CAP = 6144
A5_FINAL_RESERVE = 4096
_CONNECT_BACKOFF = (0.5, 1.0, 2.0)


class PreflightError(ValueError):
    """The local tokenizer or context guard prevented completion dispatch."""


class _CaptureClient(OpenAI):
    def __deepcopy__(self, memo):
        # DSPy copies call options before dispatch. The one-request HTTP client
        # owns a connection pool and must stay live until the response is read.
        return self


class _AsyncRequestClient(AsyncOpenAI):
    def __deepcopy__(self, memo):
        return self


class _ConnectRetryTransport(httpx.HTTPTransport):
    def handle_request(self, request: httpx.Request) -> httpx.Response:
        # A ConnectError occurs before the request can be written. An I/O error
        # after connection establishment must propagate without replaying the POST.
        for delay in _CONNECT_BACKOFF:
            try:
                return super().handle_request(request)
            except httpx.ConnectError:
                sleep(delay)
        return super().handle_request(request)


class _AsyncConnectRetryTransport(httpx.AsyncHTTPTransport):
    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        for delay in _CONNECT_BACKOFF:
            try:
                return await super().handle_async_request(request)
            except httpx.ConnectError:
                await asyncio.sleep(delay)
        return await super().handle_async_request(request)


@dataclass
class A5Attempt:
    phase: str
    compact: Callable[[dict], Iterator[dict]] | None = None
    overflow_kind: str = "overflow"
    render_compact: Callable[[], Iterator[list[dict]]] | None = None
    truncated: bool = False
    reached_ceiling: bool = False
    output_format: str = "chat"


active_a5_attempt: ContextVar[A5Attempt | None] = ContextVar("active_a5_attempt", default=None)


@contextmanager
def a5_attempt(phase: str, *, compact=None, overflow_kind="overflow"):
    attempt = A5Attempt(phase, compact, overflow_kind)
    token = active_a5_attempt.set(attempt)
    try:
        yield attempt
    finally:
        active_a5_attempt.reset(token)


class MeteredLM(dspy.LM):
    """dspy.LM that keeps running call and token totals.

    `input_tokens` counts every prompt token, cached or not. `cache_read_tokens` and
    `cache_write_tokens` say how many of them were served from or written to the prompt
    cache (billed at about 0.1x and 1.25x of normal input on the Claude API)."""

    def __init__(self, *args, a3_context_cap: bool = False, connect_retries: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.a3_context_cap = a3_context_cap
        self.connect_retries = connect_retries
        self.calls = self.input_tokens = self.output_tokens = 0
        self.cache_read_tokens = self.cache_write_tokens = 0
        self.a5_compaction_count = Counter()
        self.preflight_errors = []
        self.response_observer = None

    def _strip(self, kwargs: dict) -> dict:
        # Current Claude models reject sampling parameters; drop any passed per call.
        if self.model.startswith("anthropic/"):
            kwargs.pop("temperature", None)
            self.kwargs.pop("temperature", None)
        if self.response_observer is not None:
            kwargs["extra_body"] = {
                **self.kwargs.get("extra_body", {}),
                **kwargs.get("extra_body", {}),
                "return_token_ids": True,
            }
        return kwargs

    def _prompt_tokens(self, prompt, messages, options: dict) -> int:
        extra = options.get("extra_body") or {}
        try:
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
        except httpx.RequestError as exc:
            raise PreflightError(f"A3 prompt tokenization failed: {type(exc).__name__}: {exc}") from exc
        if response.status_code != 200:
            raise PreflightError(f"A3 prompt tokenization failed with HTTP {response.status_code}")
        try:
            count = response.json()["count"]
        except (ValueError, TypeError, KeyError) as exc:
            raise PreflightError(f"A3 prompt tokenization returned an invalid count: {exc}") from exc
        if type(count) is not int or count < 0:
            raise PreflightError(f"A3 prompt tokenization returned an invalid count: {count!r}")
        return count

    def _budget_request(self, prompt, messages, kwargs):
        options = self.kwargs | kwargs
        attempt = active_a5_attempt.get()
        try:
            count = self._prompt_tokens(prompt, messages, options)
            configured = options.get("max_tokens") or 12288
            if attempt is None:
                if count >= A3_CONTEXT_LIMIT:
                    raise PreflightError(
                        f"A3 prompt leaves no safe output budget: {count} prompt tokens, "
                        f"context limit {A3_CONTEXT_LIMIT}"
                    )
                return messages, min(configured, 12288, A3_CONTEXT_LIMIT - count)
            final = attempt.phase == "final_count"
            cap = A5_FINAL_CAP if final else A5_EXPLORE_CAP
            reserve = A5_FINAL_RESERVE if final else A5_EXPLORE_CAP
            if count + reserve > A3_CONTEXT_LIMIT and attempt.render_compact is not None:
                for compact_messages in attempt.render_compact():
                    count = self._prompt_tokens(prompt, compact_messages, options)
                    if count + reserve <= A3_CONTEXT_LIMIT:
                        messages = compact_messages
                        self.a5_compaction_count[attempt.overflow_kind] += 1
                        break
            allowance = min(configured, cap, A3_CONTEXT_LIMIT - count)
            if allowance < reserve:
                raise PreflightError(
                    f"A5 {attempt.phase} preflight: {count} prompt tokens leave "
                    f"{allowance} output tokens, need {reserve} (context limit {A3_CONTEXT_LIMIT})"
                )
            return messages, allowance
        except PreflightError as exc:
            self.preflight_errors.append(str(exc))
            raise

    def _finish_attempt(self, response):
        attempt = active_a5_attempt.get()
        if attempt is not None and response is not None and attempt.phase != "final_count":
            attempt.truncated |= any(
                choice.finish_reason == "length" for choice in (getattr(response, "choices", None) or [])
            )
            usage = getattr(response, "usage", None)
            attempt.reached_ceiling |= (getattr(usage, "completion_tokens", 0) or 0) >= A5_EXPLORE_CAP
        return response

    def forward(self, prompt=None, messages=None, **kwargs):
        if self.a3_context_cap:
            messages, kwargs["max_tokens"] = self._budget_request(prompt, messages, kwargs)
        options = self._strip(kwargs)
        if self.response_observer is None and not self.connect_retries:
            return self._finish_attempt(super().forward(prompt=prompt, messages=messages, **options))

        def observe(response: httpx.Response) -> None:
            if response.is_success and response.request.url.path.endswith("/chat/completions"):
                response.read()
                self.response_observer(response.json(), active_a5_attempt.get())

        hooks = {"response": [observe]} if self.response_observer is not None else None
        transport = _ConnectRetryTransport() if self.connect_retries else None
        with _CaptureClient(api_key=self.kwargs["api_key"], base_url=self.kwargs["api_base"],
                            max_retries=self.kwargs["max_retries"], timeout=self.kwargs["timeout"],
                            http_client=httpx.Client(event_hooks=hooks, transport=transport)) as client:
            return self._finish_attempt(super().forward(prompt=prompt, messages=messages,
                                                        client=client, **options))

    async def aforward(self, prompt=None, messages=None, **kwargs):
        if self.a3_context_cap:
            messages, kwargs["max_tokens"] = await asyncio.to_thread(self._budget_request, prompt, messages, kwargs)
        options = self._strip(kwargs)
        if self.connect_retries:
            async with _AsyncRequestClient(
                api_key=self.kwargs["api_key"], base_url=self.kwargs["api_base"],
                max_retries=0, timeout=self.kwargs["timeout"],
                http_client=httpx.AsyncClient(transport=_AsyncConnectRetryTransport()),
            ) as client:
                return self._finish_attempt(await super().aforward(prompt=prompt, messages=messages,
                                                                  client=client, **options))
        return self._finish_attempt(await super().aforward(prompt=prompt, messages=messages, **options))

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
    return MeteredLM(model_id, cache=False, num_retries=retries, a3_context_cap=a3_context_cap,
                     connect_retries=vllm_single_attempt, **kwargs)
