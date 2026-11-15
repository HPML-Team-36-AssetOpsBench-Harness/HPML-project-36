"""Coverage check for the label-and-count harness: every retrieved record must be
labeled exactly once, and nothing else."""

from __future__ import annotations


def verify(retrieved_ids: list[str], labeled_ids: list[str]) -> dict:
    retrieved = set(retrieved_ids)
    labeled = set(labeled_ids)
    seen: set[str] = set()
    duplicates = {i for i in labeled_ids if i in seen or seen.add(i)}
    return {
        "retrieved": len(retrieved),
        "labeled": len(labeled),
        "missing": sorted(retrieved - labeled),
        "unexpected": sorted(labeled - retrieved),
        "duplicates": sorted(duplicates),
    }
