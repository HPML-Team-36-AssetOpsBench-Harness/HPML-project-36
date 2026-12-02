"""Collect numeric label-once telemetry through the existing DSPy callbacks."""

from collections import Counter
from time import perf_counter

import dspy
from dspy.utils.callback import BaseCallback


class QuestionMetrics(BaseCallback):
    def __init__(self, lm):
        self.lm = lm
        self.history_start = len(lm.history)
        self.phases = {}
        self.pending = {}
        self.client_timeouts = 0
        self.client_connection_errors = 0

    def on_module_start(self, call_id, instance, inputs):
        if isinstance(instance, dspy.Predict):
            fields = instance.signature.output_fields
            name = next((field for field in fields if field != "reasoning"), "predict")
            self.pending[call_id] = (name, perf_counter(), self.lm.calls, self.lm.output_tokens)

    def on_module_end(self, call_id, outputs, exception):
        if call_id in self.pending:
            name, started, calls, out_tokens = self.pending.pop(call_id)
            phase = self.phases.setdefault(name, {"seconds": 0.0, "calls": 0, "output_tokens": 0})
            phase["seconds"] += perf_counter() - started
            phase["calls"] += self.lm.calls - calls
            phase["output_tokens"] += self.lm.output_tokens - out_tokens

    def on_lm_end(self, call_id, outputs, exception):
        if isinstance(exception, TimeoutError) or type(exception).__name__ in {"Timeout", "APITimeoutError", "LMTimeoutError", "ReadTimeout"}:
            self.client_timeouts += 1
        elif isinstance(exception, ConnectionError) or type(exception).__name__ in {"APIConnectionError", "ServiceUnavailableError"}:
            self.client_connection_errors += 1

    def summary(self) -> dict:
        finish_reasons = Counter()
        contexts = []
        responses = []
        for entry in self.lm.history[self.history_start:]:
            usage = entry.get("usage") or {}
            if usage.get("prompt_tokens") is not None and usage.get("completion_tokens") is not None:
                contexts.append(usage["prompt_tokens"] + usage["completion_tokens"])
            choices = getattr(entry.get("response"), "choices", []) or []
            reasons = [getattr(choice, "finish_reason", None) or "unknown" for choice in choices]
            finish_reasons.update(reasons)
            responses.append({
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
                "finish_reason": reasons[0] if reasons else "unknown",
            })
        return {
            "phases": self.phases,
            "responses": responses,
            "finish_reasons": dict(finish_reasons),
            "per_call_context_tokens": contexts,
            "max_observed_context_tokens": max(contexts, default=None),
            "client_timeouts": self.client_timeouts,
            "client_connection_errors": self.client_connection_errors,
        }
