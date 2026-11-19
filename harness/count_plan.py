"""Execute a restricted, auditable count plan over pre-tagged work orders."""

from __future__ import annotations

import dspy

from harness.program import RAW_FIELDS
from harness.tagging import KINDS


class WriteCountPlan(dspy.Signature):
    """Translate the question into distinct work-order counts over the supplied rows.

    Return JSON {"groups": [{"key": null, "where": {"status": "COMP"}}]} for a
    single scalar count, or one group with the exact requested key for each
    output field. Filters are ANDed across fields. A list of values in a field
    means OR. Allowed fields are assetnum, location, status, worktype,
    wopriority, objects, activities, states, processes, and properties.
    Put every field directly in where. For example, filtering by location and
    state uses {"where": {"location": "North", "states": "FailedState"}}.
    Use status only for the work order's lifecycle, such as approved or
    completed. Use states for the equipment's condition, such as failed
    (FailedState) or degraded (DegradedState). Do not substitute one for the other.
    Match raw field values as shown in the examples. For tags use their exact
    class names from the vocabulary. Use {} as where for an unconditional count.
    Return {"groups": []} for questions requiring relation predicates, percentages,
    counts of anything other than work orders, negation, or unsupported operations.
    The plan field must be a JSON object with a groups list.
    """

    question: str = dspy.InputField()
    data_description: str = dspy.InputField()
    term_tags: str = dspy.InputField()
    plan: dict[str, object] = dspy.OutputField(desc="Object with one groups list, or an empty groups list.")


def execute_count_plan(plan: dict, rows: list[dict]) -> dict:
    groups = plan.get("groups") if isinstance(plan, dict) else None
    if not isinstance(groups, list) or not 1 <= len(groups) <= 32:
        raise ValueError("expected between one and 32 count groups")

    def normalize(value):
        return str(value).strip().casefold()

    vocabulary = {field: {normalize(tag["class"]) for row in rows for tag in row[field]} for field in KINDS}
    aliases = {"object": "objects", "activity": "activities", "state": "states",
               "process": "processes", "property": "properties", "priority": "wopriority"}
    evidence = {}
    for group in groups:
        if not isinstance(group, dict) or group.keys() != {"key", "where"}:
            raise ValueError("expected a key and a where object")
        key, where = group["key"], group["where"]
        if key is None:
            if len(groups) != 1:
                raise ValueError("a scalar count must be the only group")
        elif not isinstance(key, str) or not key.strip() or key in evidence:
            raise ValueError("count groups require distinct nonempty keys")
        if not isinstance(where, dict):
            raise ValueError("unsupported field in count plan")
        checks = {}
        for field, raw in where.items():
            field = aliases.get(field, field)
            if field in checks or field not in RAW_FIELDS + tuple(KINDS):
                raise ValueError("unsupported or duplicated field in count plan")
            values = raw if isinstance(raw, list) else [raw]
            if not values or not all(type(value) in (str, int) for value in values):
                raise ValueError("invalid filter value")
            checks[field] = {normalize(value) for value in values}
            if field in vocabulary and not checks[field] <= vocabulary[field]:
                raise ValueError("class absent from the supplied vocabulary")
        matched = []
        for row in rows:
            if all((any(normalize(tag["class"]) in values for tag in row[field]) if field in KINDS
                    else row[field] is not None and normalize(row[field]) in values)
                   for field, values in checks.items()):
                matched.append(row["id"])
        evidence[key] = list(dict.fromkeys(matched))

    counts = {key: len(ids) for key, ids in evidence.items()}
    return {"answer": counts[None] if None in counts else counts,
            "counted_ids": list(dict.fromkeys(record for ids in evidence.values() for record in ids)),
            "group_ids": evidence}
