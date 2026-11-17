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
from experiments.api_config import APIConfig, NANO

MODEL = 'gpt-5-nano-2025-08-07'
# Full model context/output limits at standard input/output rates. Cached input
# is deliberately charged at the more conservative standard input price.
RESERVATION = Decimal('0.0712')


class BudgetExceeded(RuntimeError):
    pass


def token_cost(inp: int, out: int) -> Decimal:
    return NANO.cost(inp, out)  # Historical OpenAI pilots are never repriced.


def ledger_config(data: dict) -> APIConfig:
    config = APIConfig.from_dict(data['api_config']) if 'api_config' in data else NANO
    if data.get('model', MODEL) != config.model:
        raise ValueError('Ledger model/configuration mismatch')
    return config


def field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def usage_totals(usage, config: APIConfig) -> tuple[int, int]:
    inp, out = field(usage, 'prompt_tokens'), field(usage, 'completion_tokens')
    config.cost(inp, out)
    total = field(usage, 'total_tokens')
    if total is not None and (type(total) is not int or total != inp+out):
        raise ValueError('Inconsistent API usage total')
    for details, name, bound in [('prompt_tokens_details', 'cached_tokens', inp),
                                  ('completion_tokens_details', 'reasoning_tokens', out)]:
        subset = field(field(usage, details), name)
        if subset is not None and (type(subset) is not int or not 0 <= subset <= bound):
            raise ValueError('Inconsistent API usage details')
    return inp, out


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
    config = ledger_config(data)
    if (amount(data['round_limit_usd']) > 2 or amount(data['total_limit_usd']) != 20
            or amount(data['prior_upper_usd']) > 20
            or not isinstance(data['requests'],list)):
        raise ValueError('Invalid budget ledger')
    used = Decimal('0')
    for request in data['requests']:
        if request['stage'] not in {'rollout','reflection'}:
            raise ValueError('Invalid budget stage')
        if request['status']=='reserved':
            expected = config.reservation
        elif request['status']=='settled':
            expected = config.cost(request.get('input_tokens'),request.get('output_tokens'))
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
    def __init__(self, path: Path, *, api_config: APIConfig | None = None):
        self.path = Path(path)
        data = json.loads(self.path.read_text())
        self.api_config = ledger_config(data)
        ledger_upper_bound(data)
        if api_config is not None and self.api_config != api_config:
            raise ValueError('API configuration differs from checkpoint')

    @classmethod
    def create(cls, path: Path, *, round_limit='2', prior_upper='0', api_config: APIConfig | None = None):
        config = APIConfig.from_dict(api_config.to_dict()) if api_config is not None else NANO
        data = {'round_id':uuid.uuid4().hex, 'model':config.model,
                'round_limit_usd': str(round_limit), 'total_limit_usd': '20',
                'prior_upper_usd': str(prior_upper), 'requests': []}
        if api_config is not None:
            data['api_config'] = config.to_dict()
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
            if ledger_config(data) != self.api_config:
                raise ValueError('API configuration changed during run')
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

    def reserve(self, stage: str, *, parameters: dict | None = None) -> int:
        if stage not in {'rollout', 'reflection'}:
            raise ValueError('Unknown budget stage')
        with self._locked() as data:
            if 'api_config' in data and any(r['status']=='reserved' for r in data['requests']):
                raise RuntimeError('Unsettled API request; stop before another call')
            used = sum((Decimal(r['upper_usd']) for r in data['requests']), Decimal('0'))
            reservation = self.api_config.reservation
            next_used = used + reservation
            if (next_used > Decimal(data['round_limit_usd'])
                    or Decimal(data['prior_upper_usd']) + next_used > Decimal(data['total_limit_usd'])):
                raise BudgetExceeded('API budget boundary reached')
            ticket = len(data['requests'])
            data['requests'].append({'stage': stage, 'upper_usd': str(reservation),
                                     'status': 'reserved', 'started_at': time.time()})
            if parameters is not None:
                data['requests'][-1]['request_parameters'] = parameters
        return ticket

    def settle(self, ticket: int, usage, *, actual_model: str | None = None) -> None:
        inp, out = usage_totals(usage, self.api_config)
        charge = self.api_config.cost(inp,out)
        with self._locked() as data:
            entry = data['requests'][ticket]
            if entry['status'] != 'reserved':
                raise ValueError('Request already settled')
            entry.update(status='settled', upper_usd=str(charge), input_tokens=inp,
                         output_tokens=out, finished_at=time.time())
            if actual_model is not None:
                entry['actual_model'] = actual_model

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
    config = budget.api_config
    if kwargs.get('model', config.model) != config.model or kwargs.get('stream', False):
        raise ValueError('Only the fixed non-streaming model is budgeted')
    for key in ('max_tokens', 'max_completion_tokens'):
        if key in kwargs and (type(kwargs[key]) is not int or not 0 < kwargs[key] <= config.max_output_tokens):
            raise ValueError('Request output exceeds configured billable bound')
    parameters = {k:kwargs[k] for k in ('model','stream','max_tokens','max_completion_tokens',
        'temperature','top_p','seed','reasoning_effort') if k in kwargs}
    ticket = budget.reserve(stage, parameters=parameters)
    # Errors, cancellation and process death deliberately leave a full reservation.
    response = await create(**kwargs)
    actual = field(response, 'model')
    if 'api_config' in json.loads(budget.path.read_text()) and actual not in config.response_models:
        raise ValueError('Unexpected response model; reservation retained')
    budget.settle(ticket, field(response, 'usage'), actual_model=actual)
    return response
