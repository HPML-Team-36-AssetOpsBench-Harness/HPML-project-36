import pytest

from evaluation.score import key_closeness, strict_match, summarize, tolerant_match


def test_strict():
    assert strict_match("211", 211)
    assert strict_match(" 1,076 ", "1076")
    assert not strict_match("211 work orders", 211)
    assert not strict_match("", 0)


def test_tolerant():
    assert tolerant_match("There are 211 work orders.", 211)
    assert not tolerant_match("Between 200 and 211.", 211)
    assert not tolerant_match("none", 0)


def _item(gold, model, exact=False, delta_1=None):
    return {"key": "answer", "gold_value": gold, "model_value": model, "exact": exact, "delta_1_match": delta_1}


def test_closeness_equal():
    assert key_closeness(_item("52", "52", exact=True)) == 1.0


def test_closeness_ratio():
    assert key_closeness(_item("52", "54")) == pytest.approx(52 / 54)
    assert key_closeness(_item("44", "99")) == pytest.approx(44 / 99)


def test_closeness_zero_and_missing():
    assert key_closeness(_item("5", "0")) == 0.0
    assert key_closeness(_item("0", "5")) == 0.0
    assert key_closeness(_item("5", "MISSING")) == 0.0
    assert key_closeness(_item("5", "nan")) == 0.0
    assert key_closeness(_item("5", "inf")) == 0.0


def test_closeness_text():
    assert key_closeness(_item("wear", "wear", exact=True)) == 1.0
    assert key_closeness(_item("wear", "pressure")) == 0.0


def test_summarize():
    official = {
        "strict_exact_match_accuracy": 0.0,
        "details": [_item("10", "10", exact=True, delta_1=True), _item("10", "11", delta_1=True), _item("10", "20")],
    }
    s = summarize(official)
    assert s["strict"] is False
    assert s["closeness"] == pytest.approx((1 + 10 / 11 + 0.5) / 3, abs=1e-4)
    assert s["within_1"] == pytest.approx(2 / 3, abs=1e-4)


def test_primary_uses_real_upstream_wrapper_pass_flag():
    assert summarize({'official_passed': False, 'strict_exact_match_accuracy': 1.0})['strict'] is False
    assert summarize({'official_passed': True, 'strict_exact_match_accuracy': 0.0})['strict'] is True


def test_auxiliary_means_are_over_gold_keys_not_extra_model_keys():
    score = summarize({'strict_exact_match_accuracy': 0.0, 'details': [
        _item('10', '10', exact=True, delta_1=True),
        {'key': 'extra', 'gold_value': 'NOT_IN_GOLD', 'model_value': '99', 'match_type': 'extra'},
    ]})
    assert score['strict'] is False
    assert score['closeness'] == score['within_1'] == 1.0
    assert len(score['keys']) == 1
