"""Optional process-wide call ceiling for bounded pilots, with a private ledger."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time


class BudgetExceeded(RuntimeError):
    pass


class CallBudget:
    def __init__(self, limit: int, ledger: Path):
        if limit <= 0:
            raise ValueError('Call limit must be positive')
        self.limit, self.ledger = limit, Path(ledger)
        self.lock = threading.Lock()
        self.used = 0
        if self.ledger.exists():
            records = [json.loads(line) for line in self.ledger.read_text().splitlines()]
            if [r['attempt'] for r in records] != list(range(1, len(records) + 1)):
                raise ValueError('Invalid call ledger')
            self.used = len(records)

    def reserve(self, model: str) -> None:
        with self.lock:
            if self.used >= self.limit:
                raise BudgetExceeded('Configured LM call ceiling reached')
            record = {'attempt': self.used + 1, 'model': model,
                      'utc': datetime.now(timezone.utc).isoformat()}
            with self.ledger.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record) + '\n')
            self.used += 1


ACTIVE: CallBudget | None = None
DEADLINE: ContextVar[float | None] = ContextVar('lm_deadline', default=None)


@contextmanager
def deadline(seconds: float):
    token = DEADLINE.set(time.monotonic() + seconds)
    try:
        yield
        if time.monotonic() > DEADLINE.get():
            raise TimeoutError('Scenario deadline reached')
    finally:
        DEADLINE.reset(token)


def before_request(model: str) -> float | None:
    end = DEADLINE.get()
    remaining = None if end is None else end - time.monotonic()
    if remaining is not None and remaining <= 0:
        raise TimeoutError('Scenario deadline reached')
    if ACTIVE is not None:
        ACTIVE.reserve(model)
    return remaining
