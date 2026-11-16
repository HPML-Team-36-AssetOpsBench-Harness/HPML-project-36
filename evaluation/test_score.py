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


def test_test_split_opens_only_inside_final_evaluation(monkeypatch, tmp_path):
    import json as _json

    import pytest

    from evaluation import scenario as sc

    splits = tmp_path / "splits.json"
    splits.write_text(_json.dumps({"train": [1], "val": [2], "test": [3]}), encoding="utf-8")
    monkeypatch.setattr(sc, "SPLITS_FILE", splits)
    with pytest.raises(PermissionError):
        sc.load_split("test")
    with pytest.raises(PermissionError):
        sc._check_not_test("3", allow_test=False)
    with sc.final_evaluation():
        assert sc.load_split("test") == ["3"]
        sc._check_not_test("3", allow_test=False)
    with pytest.raises(PermissionError):
        sc.load_split("test")
