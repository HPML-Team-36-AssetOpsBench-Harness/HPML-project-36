"""Answer scoring. Strict exact match is the primary metric; tolerant match is reported
separately and never replaces it."""

from __future__ import annotations

import re

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _to_number(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def strict_match(pred, gold) -> bool:
    """The whole prediction must be exactly the gold number (commas and whitespace aside)."""
    p, g = _to_number(str(pred).strip()), _to_number(str(gold).strip())
    return p is not None and p == g


def tolerant_match(pred, gold, rel_tol: float = 0.0) -> bool:
    """Accepts a prediction that contains exactly one number equal to gold."""
    nums = _NUMBER.findall(str(pred))
    g = _to_number(str(gold).strip())
    if len(nums) != 1 or g is None:
        return False
    p = _to_number(nums[0])
    return p is not None and abs(p - g) <= rel_tol * abs(g)


def score(pred, gold) -> dict:
    return {"strict": strict_match(pred, gold), "tolerant": tolerant_match(pred, gold)}
