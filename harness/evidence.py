"""Verify exploration checks against tagged work-order rows."""

from __future__ import annotations

import re

from harness.program import RAW_FIELDS
from harness.tagging import KINDS

POLICIES = ("fixed-two", "fixed-one", "evidence")
MAX_CHECKS = 8
_CHECK_FIELDS = {
    "raw": {"kind", "field", "value"},
    "tag": {"kind", "field", "value"},
    "relation": {"kind", "type", "head", "tail"},
    "group": {"kind", "field"},
}
_GROUP_QUESTION = re.compile(r"\b(?:group(?:ed)? by|for each|breakdown|per (?:location|asset|category|group))\b", re.I)
_RELATION_QUESTION = re.compile(r"\b(?:linked|related|relationships?|part of|contains|associated with)\b", re.I)
_STATE_QUESTION = re.compile(r"\b(?:failed|degraded|inoperable)\b", re.I)
_GROUP_FIELDS = {
    "location": "location", "site": "location", "asset": "assetnum", "asset number": "assetnum",
    "status": "status", "work type": "worktype", "priority": "wopriority",
}
_NAMED_GROUP = re.compile(
    r"\b(?:by|for each|per) (location|site|asset number|asset|status|work type|priority)\b", re.I
)


def _normalize(value: str | int) -> str:
    return " ".join(str(value).casefold().split())


def _text(value) -> bool:
    return isinstance(value, str) and 0 < len(value.strip()) <= 120


def _check_shape(check: dict) -> bool:
    kind = check.get("kind")
    if not isinstance(kind, str) or kind not in _CHECK_FIELDS or check.keys() != _CHECK_FIELDS[kind]:
        return False
    if kind == "relation":
        return all(_text(check[key]) for key in ("type", "head", "tail"))
    if kind == "tag":
        return check["field"] in KINDS and _text(check["value"])
    if check["field"] not in RAW_FIELDS:
        return False
    return kind == "group" or _text(check["value"]) or type(check["value"]) is int


def _matching_rows(check: dict, rows: list[dict]) -> set[int]:
    kind = check["kind"]
    if kind == "relation":
        edge = tuple(_normalize(check[key]) for key in ("type", "head", "tail"))
        return {i for i, row in enumerate(rows) if any(
            edge == (_normalize(rel["type"]), _normalize(rel["head"]["class"]), _normalize(rel["tail"]["class"]))
            for rel in row["relations"]
        )}
    field = check["field"]
    if kind == "group":
        return {i for i, row in enumerate(rows) if row.get(field) is not None and _normalize(row[field])}
    expected = _normalize(check["value"])
    if kind == "tag":
        return {i for i, row in enumerate(rows) if any(
            _normalize(tag["class"]) == expected for tag in row[field]
        )}
    return {i for i, row in enumerate(rows) if row.get(field) is not None and _normalize(row[field]) == expected}


def assess_checks(question: str, checks: list[dict], rows: list[dict]) -> dict:
    """Return structural support, including conservative overlap for multiple conditions.

    Support refers to the proposed checks. The gate cannot establish that the probe
    model interpreted every part of the question correctly.
    """
    if (not isinstance(checks, list) or not 1 <= len(checks) <= MAX_CHECKS
            or not all(isinstance(check, dict) and _check_shape(check) for check in checks)):
        return {"status": "invalid", "checks": [], "missing_kinds": [], "missing_group_fields": [], "joint_rows": None}
    matches = [_matching_rows(check, rows) for check in checks]
    kinds = {check["kind"] for check in checks}
    missing = [kind for kind, pattern in (("group", _GROUP_QUESTION), ("relation", _RELATION_QUESTION))
               if pattern.search(question) and kind not in kinds]
    if _STATE_QUESTION.search(question) and not any(
        check.get("field") == "states" or check["kind"] == "relation" for check in checks
    ):
        missing.append("state")
    named_groups = {_GROUP_FIELDS[m.casefold()] for m in _NAMED_GROUP.findall(question)}
    observed_groups = {check["field"] for check in checks if check["kind"] == "group"}
    missing_group_fields = sorted(named_groups - observed_groups)
    joint = len(set.intersection(*matches))
    if missing or missing_group_fields:
        status = "missing_kind"
    elif not all(matches):
        status = "unsupported"
    elif not joint:
        status = "no_joint_rows"
    else:
        status = "supported"
    return {"status": status, "checks": [{"kind": check["kind"], "rows": len(found)}
                                        for check, found in zip(checks, matches, strict=True)],
            "missing_kinds": missing, "missing_group_fields": missing_group_fields, "joint_rows": joint}
