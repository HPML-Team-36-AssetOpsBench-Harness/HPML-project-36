"""Wall-clock time and per-model token deltas for each phase of a run."""

from __future__ import annotations

import time
from contextlib import contextmanager


class Meter:
    def __init__(self, **lms):
        self.lms = lms
        self.phases: dict[str, dict] = {}

    @contextmanager
    def phase(self, name: str):
        before = {k: (lm.calls, lm.input_tokens, lm.output_tokens) for k, lm in self.lms.items()}
        start = time.perf_counter()
        yield
        record: dict = {"seconds": round(time.perf_counter() - start, 1)}
        for k, lm in self.lms.items():
            calls, inp, out = before[k]
            record[k] = {
                "calls": lm.calls - calls,
                "input_tokens": lm.input_tokens - inp,
                "output_tokens": lm.output_tokens - out,
            }
        self.phases[name] = record
