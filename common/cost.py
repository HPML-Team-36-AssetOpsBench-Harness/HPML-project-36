"""Estimate what a run cost from its token counts (list prices, USD per million tokens).

Prices are the Claude API list prices (as of 2026-11). Cache reads cost 0.1x the input price
and 5-minute cache writes 1.25x. `input_tokens` is every prompt token, cached or not, as
MeteredLM counts it.
"""

from __future__ import annotations

PRICES = {  # model name without the provider prefix: (input, output)
    "claude-opus-5": (5.00, 25.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),  # prompts up to 100K tokens; ours are far below
}


def cost(model: str, input_tokens: int, output_tokens: int, cache_read: int = 0, cache_write: int = 0) -> float | None:
    """Dollars for these tokens, or None if the model's price is unknown."""
    price = PRICES.get(model.split("/")[-1])
    if price is None:
        return None
    p_in, p_out = price
    plain = max(0, input_tokens - cache_read - cache_write)
    return (plain * p_in + cache_read * p_in * 0.1 + cache_write * p_in * 1.25 + output_tokens * p_out) / 1e6


def usd(value: float | None) -> str:
    return "unknown" if value is None else f"${value:.2f}"
