"""Explicit, key-free API and conservative token-pricing configuration."""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
from urllib.parse import urlsplit


@dataclass(frozen=True)
class APIConfig:
    provider: str
    base_url: str
    model: str
    response_models: tuple[str, ...]
    input_per_million: Decimal
    output_per_million: Decimal
    max_input_tokens: int
    max_output_tokens: int
    pricing_source: str

    @classmethod
    def from_dict(cls, data: dict) -> 'APIConfig':
        if not isinstance(data, dict) or set(data) != set(cls.__dataclass_fields__):
            raise ValueError('Explicit API configuration fields required; keys are not allowed')
        if data['provider'] not in {'openai', 'tokenrouter'}:
            raise ValueError('Unsupported API provider')
        expected = ('gpt-5-nano-2025-08-07' if data['provider']=='openai' else 'qwen/qwen3.8-max')
        if data['model'] != expected:
            raise ValueError('Model differs from the fixed experiment')
        url = urlsplit(data['base_url']) if isinstance(data['base_url'], str) else None
        if (url is None or url.scheme != 'https' or not url.hostname or url.username
                or url.password or url.query or url.fragment or any(c.isspace() for c in data['base_url'])):
            raise ValueError('API endpoint must be an explicit HTTPS URL without credentials')
        if data['provider']=='openai' and data['base_url']!='https://api.openai.com/v1':
            raise ValueError('Unexpected OpenAI endpoint')
        aliases = data['response_models']
        if (not isinstance(aliases, (list, tuple)) or not aliases
                or any(type(s) is not str or not s.strip() for s in aliases)
                or len(set(aliases)) != len(aliases)):
            raise ValueError('Approved response model identifiers required')
        rates = {}
        for key in ('input_per_million', 'output_per_million'):
            try:
                value = Decimal(str(data[key]))
            except (InvalidOperation, ValueError):
                raise ValueError('Confirmed token prices required before any API call') from None
            if not value.is_finite() or value <= 0:
                raise ValueError('Confirmed positive token prices required')
            rates[key] = value
        for key, minimum in [('max_input_tokens', 100000), ('max_output_tokens', 64000)]:
            if type(data[key]) is not int or data[key] < minimum:
                raise ValueError('Confirmed billable token bounds must cover the original runner')
        if type(data['pricing_source']) is not str or not data['pricing_source'].strip():
            raise ValueError('Token price provenance required')
        return cls(**{**data, **rates, 'response_models': tuple(aliases)})

    @classmethod
    def load(cls, path: Path) -> 'APIConfig':
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_dict(self) -> dict:
        return {**self.__dict__, 'response_models': list(self.response_models),
                'input_per_million': str(self.input_per_million),
                'output_per_million': str(self.output_per_million)}

    def cost(self, inp: int, out: int) -> Decimal:
        if (type(inp) is not int or type(out) is not int
                or not 0 <= inp <= self.max_input_tokens or not 0 <= out <= self.max_output_tokens):
            raise ValueError('Missing or invalid API usage')
        # Cached/reasoning details are subsets, not additional tokens. Ignore
        # discounts; confirmed rates must upper-bound all billed token classes.
        return (inp*self.input_per_million + out*self.output_per_million)/Decimal(1000000)

    @property
    def reservation(self) -> Decimal:
        return self.cost(self.max_input_tokens, self.max_output_tokens)

    def client_options(self) -> dict:
        return {'base_url': self.base_url, 'max_retries': 0, 'timeout': 600}


NANO = APIConfig.from_dict(dict(provider='openai', base_url='https://api.openai.com/v1',
    model='gpt-5-nano-2025-08-07', response_models=['gpt-5-nano-2025-08-07'],
    input_per_million='0.05', output_per_million='0.40', max_input_tokens=400000,
    max_output_tokens=128000, pricing_source='https://developers.openai.com/api/docs/models/gpt-5-nano'))
