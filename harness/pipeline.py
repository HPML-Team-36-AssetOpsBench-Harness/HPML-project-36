"""H1 harness: interpret -> retrieve -> record-level decisions -> deterministic
aggregation -> verification. The original question is never modified; the internal
interpretation is logged separately.

The LLM stages (`interpret`, `decide`) are stubs. Aggregation and verification are
plain code so counts never come from the model.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Interpretation:
    question: str                                        # verbatim original
    include_rules: list[str] = field(default_factory=list)
    exclude_rules: list[str] = field(default_factory=list)
    ambiguities: list[str] = field(default_factory=list)  # what the question leaves open


@dataclass(frozen=True)
class Decision:
    record_id: str
    include: bool
    evidence: str


@dataclass
class HarnessResult:
    answer: object
    interpretation: Interpretation
    decisions: list[Decision]
    checks: dict


def interpret(question: str, lm) -> Interpretation:
    raise NotImplementedError


def decide(records: list[dict], interp: Interpretation, lm) -> list[Decision]:
    raise NotImplementedError


def aggregate_count(decisions: list[Decision]) -> int:
    """Count included records, deduplicated by record ID. Conflicting decisions for one
    ID are an error, not something to resolve silently."""
    by_id: dict[str, bool] = {}
    for d in decisions:
        if d.record_id in by_id and by_id[d.record_id] != d.include:
            raise ValueError(f"conflicting decisions for record {d.record_id}")
        by_id[d.record_id] = d.include
    return sum(by_id.values())


def verify(retrieved_ids: list[str], decisions: list[Decision]) -> dict:
    decided = [d.record_id for d in decisions]
    retrieved = set(retrieved_ids)
    return {
        "retrieved": len(retrieved),
        "decided": len(set(decided)),
        "missing": sorted(retrieved - set(decided)),
        "unexpected": sorted(set(decided) - retrieved),
        "duplicates": sorted({i for i in decided if decided.count(i) > 1}),
    }
