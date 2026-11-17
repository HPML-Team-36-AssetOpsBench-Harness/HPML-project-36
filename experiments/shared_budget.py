"""A locked, persistent request budget shared by rollout and reflection."""

from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import fcntl
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

MODEL = 'gpt-5-nano-2025-08-07'
# Full model context/output limits at standard input/output rates. Cached input
# is deliberately charged at the more conservative standard input price.
RESERVATION = Decimal('0.0712')


class BudgetExceeded(RuntimeError):
    pass


def token_cost(inp: int, out: int) -> Decimal:
    if type(inp) is not int or type(out) is not int or not 0 <= inp <= 400000 or not 0 <= out <= 128000:
        raise ValueError('Missing or invalid API usage')
    return (Decimal(inp)*Decimal('0.05') + Decimal(out)*Decimal('0.40'))/Decimal(1000000)


def amount(value) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError('Invalid budget amount') from None
    if not result.is_finite() or result < 0:
        raise ValueError('Invalid budget amount')
    return result


def ledger_upper_bound(data: dict) -> Decimal:
    """Validate a ledger and count only its own requests, never its prior header."""
    if (amount(data['round_limit_usd']) > 2 or amount(data['total_limit_usd']) != 20
            or amount(data['prior_upper_usd']) > 20 or data.get('model',MODEL) != MODEL
            or not isinstance(data['requests'],list)):
        raise ValueError('Invalid budget ledger')
    used = Decimal('0')
    for request in data['requests']:
        if request['stage'] not in {'rollout','reflection'}:
            raise ValueError('Invalid budget stage')
        if request['status']=='reserved':
            expected = RESERVATION
        elif request['status']=='settled':
            expected = token_cost(request.get('input_tokens'),request.get('output_tokens'))
        else:
            raise ValueError('Invalid budget request status')
        if amount(request['upper_usd']) != expected:
            raise ValueError('Inconsistent request charge')
        used += expected
    if used > amount(data['round_limit_usd']):
        raise ValueError('Ledger exceeds its round limit')
    return used


@contextmanager
def experiment_lock(parent: Path):
    """Serialize controllers so no round starts from a stale history snapshot."""
    with (Path(parent)/'.gepa-run.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another experiment controller is active') from None
        yield


class Budget:
    def __init__(self, path: Path):
        self.path = Path(path)

    @classmethod
    def create(cls, path: Path, *, round_limit='2', prior_upper='0'):
        data = {'round_id':uuid.uuid4().hex, 'model':MODEL,
                'round_limit_usd': str(round_limit), 'total_limit_usd': '20',
                'prior_upper_usd': str(prior_upper), 'requests': []}
        if not Decimal('0') <= Decimal(str(round_limit)) <= Decimal('2'):
            raise ValueError('Invalid round budget')
        if not Decimal('0') <= Decimal(str(prior_upper)) <= Decimal('20'):
            raise ValueError('Invalid prior budget')
        with Path(path).open('x') as stream:
            json.dump(data, stream)
        Path(path).chmod(0o600)
        return cls(path)

    @contextmanager
    def _locked(self):
        with self.path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = json.loads(self.path.read_text())
            ledger_upper_bound(data)
            yield data
            ledger_upper_bound(data)
            fd, name = tempfile.mkstemp(dir=self.path.parent, prefix='.budget-')
            try:
                with os.fdopen(fd, 'w') as stream:
                    json.dump(data, stream)
                os.replace(name, self.path)
            finally:
                if os.path.exists(name):
                    os.unlink(name)

    def reserve(self, stage: str) -> int:
        if stage not in {'rollout', 'reflection'}:
            raise ValueError('Unknown budget stage')
        with self._locked() as data:
            used = sum((Decimal(r['upper_usd']) for r in data['requests']), Decimal('0'))
            next_used = used + RESERVATION
            if (next_used > Decimal(data['round_limit_usd'])
                    or Decimal(data['prior_upper_usd']) + next_used > Decimal(data['total_limit_usd'])):
                raise BudgetExceeded('API budget boundary reached')
            ticket = len(data['requests'])
            data['requests'].append({'stage': stage, 'upper_usd': str(RESERVATION),
                                     'status': 'reserved', 'started_at': time.time()})
        return ticket

    def settle(self, ticket: int, usage) -> None:
        inp = getattr(usage, 'prompt_tokens', None)
        out = getattr(usage, 'completion_tokens', None)
        if type(inp) is not int or type(out) is not int or not 0 <= inp <= 400000 or not 0 <= out <= 128000:
            raise RuntimeError('Missing or invalid API usage; reservation retained')
        charge = token_cost(inp,out)
        with self._locked() as data:
            entry = data['requests'][ticket]
            if entry['status'] != 'reserved':
                raise ValueError('Request already settled')
            entry.update(status='settled', upper_usd=str(charge), input_tokens=inp,
                         output_tokens=out, finished_at=time.time())

    def carry_prior(self, prior: Decimal) -> None:
        with self._locked() as data:
            if prior < amount(data['prior_upper_usd']):
                raise ValueError('Historical budget cannot decrease')
            if prior + ledger_upper_bound(data) > 20:
                raise BudgetExceeded('Cumulative API budget boundary reached')
            data['prior_upper_usd'] = str(prior)

    def snapshot(self) -> dict:
        with self._locked() as data:
            used = sum((Decimal(r['upper_usd']) for r in data['requests']), Decimal('0'))
            return {**data, 'charged_upper_usd': str(used),
                    'cumulative_upper_usd': str(Decimal(data['prior_upper_usd'])+used)}


async def metered_call(create, budget: Budget, stage: str, **kwargs):
    if kwargs.get('model', MODEL) != MODEL or kwargs.get('stream', False):
        raise ValueError('Only the fixed non-streaming model is budgeted')
    ticket = budget.reserve(stage)
    # Errors, cancellation and process death deliberately leave a full reservation.
    response = await create(**kwargs)
    budget.settle(ticket, response.usage)
    return response
