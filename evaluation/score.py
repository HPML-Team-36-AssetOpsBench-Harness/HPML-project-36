"""Answer scoring.

Three scores per answer, all built on the official scorer's per-key comparison
(`evaluation.aob_scorer.official_scores`):

- strict: the whole answer matches (the official pass flag).
- closeness: mean over gold keys of how close each value is (see `key_closeness`).
- within_1: share of gold keys that are exact or off by at most 1.

This definition was frozen on 2026-11-13, before any harness results existed.
"""

from __future__ import annotations

import re
import math

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _to_number(text: str) -> float | None:
    try:
        value = float(str(text).replace(",", "").strip())
        return value if math.isfinite(value) else None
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


# ── Scores on top of the official per-key comparison ──


def key_closeness(item: dict) -> float:
    """One gold key from the official scorer's `details` list.

    Numeric gold: 1 if equal; 0 if the model value is missing or not a number, or if
    either value is <= 0; otherwise smaller / larger (54 vs 52 -> 0.963).
    Text gold: 1 if the official scorer marked it exact, else 0.
    """
    gold = _to_number(item.get("gold_value", ""))
    if gold is None:
        return 1.0 if item.get("exact") else 0.0
    model = _to_number(item.get("model_value", ""))
    if model is None:
        return 0.0
    if model == gold:
        return 1.0
    if gold <= 0 or model <= 0:
        return 0.0
    return min(gold, model) / max(gold, model)


def summarize(official: dict) -> dict:
    """strict / closeness / within_1 from one `official_scores` result."""
    items = [i for i in (official.get("details") or [])
             if i.get('match_type') != 'extra' and i.get('gold_value') != 'NOT_IN_GOLD']
    n = len(items)
    return {
        "strict": bool(official.get("official_passed", official.get("strict_exact_match_accuracy") == 1.0)),
        "closeness": round(sum(key_closeness(i) for i in items) / n, 4) if n else 0.0,
        "within_1": round(sum(bool(i.get("exact") or i.get("delta_1_match")) for i in items) / n, 4) if n else 0.0,
        "keys": [
            {"key": i.get("key"), "gold": i.get("gold_value"), "model": i.get("model_value"),
             "closeness": round(key_closeness(i), 4)}
            for i in items
        ],
    }
