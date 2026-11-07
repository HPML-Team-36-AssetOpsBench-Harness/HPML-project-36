from evaluation.score import strict_match, tolerant_match


def test_strict():
    assert strict_match("211", 211)
    assert strict_match(" 1,076 ", "1076")
    assert not strict_match("211 work orders", 211)
    assert not strict_match("", 0)


def test_tolerant():
    assert tolerant_match("There are 211 work orders.", 211)
    assert not tolerant_match("Between 200 and 211.", 211)
    assert not tolerant_match("none", 0)
