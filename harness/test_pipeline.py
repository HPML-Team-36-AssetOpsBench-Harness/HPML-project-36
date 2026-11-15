from harness.pipeline import verify


def test_verify_reports_gaps():
    checks = verify(["a", "b", "c"], ["a", "a", "d"])
    assert checks["missing"] == ["b", "c"]
    assert checks["unexpected"] == ["d"]
    assert checks["duplicates"] == ["a"]
    assert checks["labeled"] == 2


def test_verify_complete():
    checks = verify(["a", "b"], ["b", "a"])
    assert checks == {"retrieved": 2, "labeled": 2, "missing": [], "unexpected": [], "duplicates": []}
