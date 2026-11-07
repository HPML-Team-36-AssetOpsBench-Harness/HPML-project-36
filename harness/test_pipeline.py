import pytest

from harness.pipeline import Decision, aggregate_count, verify


def test_count_dedupes_by_id():
    ds = [Decision("a", True, ""), Decision("a", True, ""), Decision("b", False, ""), Decision("c", True, "")]
    assert aggregate_count(ds) == 2


def test_conflict_raises():
    with pytest.raises(ValueError):
        aggregate_count([Decision("a", True, ""), Decision("a", False, "")])


def test_verify_reports_gaps():
    checks = verify(["a", "b", "c"], [Decision("a", True, ""), Decision("a", True, ""), Decision("d", False, "")])
    assert checks["missing"] == ["b", "c"]
    assert checks["unexpected"] == ["d"]
    assert checks["duplicates"] == ["a"]
