"""Offline tests for the knowledge optimizer's guards (no model calls, no scorer)."""

from __future__ import annotations

from types import SimpleNamespace

from optimize.knowledge_gepa import leave_one_out, prune

# Edit "a" helps s1 and s2; "b" helps only s1; "c" helps s1, s2 and s3; "d" helps s1 and s2 but hurts s4.
EFFECTS = {"a": {"s1": 0.1, "s2": 0.1}, "b": {"s1": 0.1},
           "c": {"s1": 0.1, "s2": 0.1, "s3": 0.1}, "d": {"s1": 0.1, "s2": 0.1, "s4": -0.1}}
SIDS = ["s1", "s2", "s3", "s4"]


class FakeAdapter:
    examples = dict.fromkeys(SIDS)

    def scores(self, edits, sids=None):
        sids = sids or SIDS
        return {s: 0.5 + sum(EFFECTS[e].get(s, 0) for e in edits) for s in sids}


def test_prune_keeps_edits_that_help_two_and_hurt_none():
    kept, support = prune(FakeAdapter(), {k: "cls" for k in EFFECTS})
    assert set(kept) == {"a", "c"}
    assert support == {"a": ["s1", "s2"], "c": ["s1", "s2", "s3"]}


def test_leave_one_out_strict_and_lenient():
    kept, support = {"a": "cls", "c": "cls"}, {"a": ["s1", "s2"], "c": ["s1", "s2", "s3"]}
    strict = leave_one_out(FakeAdapter(), kept, support, need=2)
    # "a" never counts (only 1 other supporter); "c" counts everywhere (2 others remain).
    assert strict == {"s1": 0.6, "s2": 0.6, "s3": 0.6, "s4": 0.5}
    lenient = leave_one_out(FakeAdapter(), kept, support, need=1)
    assert lenient == {"s1": 0.7, "s2": 0.7, "s3": 0.6, "s4": 0.5}


def test_parse_rules_drops_digits_and_caps_count():
    from optimize.rules_gepa import MAX_RULES, parse_rules

    text = "Intro line\n- Count notes, not mentions.\n- A note with 3 groups counts thrice.\n" + \
           "\n".join(f"- rule {chr(97 + i)}" for i in range(12))
    rules = parse_rules(text).splitlines()
    assert rules[0] == "- Count notes, not mentions." and len(rules) == MAX_RULES
    assert not any(ch.isdigit() for r in rules for ch in r)
