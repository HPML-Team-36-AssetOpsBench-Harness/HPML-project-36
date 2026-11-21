"""Offline test: tagging saves progress per batch and resumes after a failure."""

import types

import pytest

from harness import tagging


def test_tag_all_saves_progress_and_resumes(monkeypatch, tmp_path):
    records = [{"wonum": f"WO{i}", "description": f"note {i}"} for i in range(5)]
    monkeypatch.setattr(tagging, "tags_path", lambda sid, model: tmp_path / "tags_x.json")
    monkeypatch.setattr(tagging, "load_records", lambda sid: records)
    monkeypatch.setattr(tagging, "load_reference", lambda: "")
    monkeypatch.setattr(tagging, "load_guidelines", lambda: "")
    monkeypatch.setattr(tagging, "make_lm", lambda model, **_: types.SimpleNamespace(calls=1, input_tokens=10,
                                                                                     output_tokens=5))
    monkeypatch.setattr(tagging.dspy, "Predict", lambda sig: None)
    seen, fail = [], {"on": True}

    def fake_batch(predict, lm, reference, guidelines, classes, batch, lenient=False, fallback=None):
        ns = [n for n, _ in batch]
        seen.append(ns)
        if fail["on"] and 5 in ns:
            raise RuntimeError("credit balance is too low")
        return {n: {k: [] for k in tagging.KINDS} | {"relations": []} for n in ns}

    monkeypatch.setattr(tagging, "_tag_batch", fake_batch)
    with pytest.raises(RuntimeError, match="progress saved"):
        tagging.tag_all("1", "m", batch_size=2, threads=1)
    assert (tmp_path / "tags_x.partial.json").exists()

    fail["on"] = False
    seen.clear()
    tags = tagging.tag_all("1", "m", batch_size=2, threads=1)
    assert seen == [[5]]  # only the failed batch's note is tagged again
    assert sorted(tags) == [f"WO{i}" for i in range(5)]
    assert not (tmp_path / "tags_x.partial.json").exists()
