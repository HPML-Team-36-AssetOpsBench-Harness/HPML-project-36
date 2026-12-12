import json

import pytest

from profiling import noise_analysis as na


@pytest.mark.parametrize("p, df, expected", [(0.975, 2, 4.3027), (0.975, 10, 2.2281), (0.8, 30, 0.8538)])
def test_t_quantiles_match_tables(p, df, expected):
    assert na.t_ppf(p, df) == pytest.approx(expected, abs=1e-3)


def test_pooled_sd_ignores_singletons():
    sd, df = na.pooled_sd([[1.0, 3.0], [10.0, 12.0, 14.0], [99.0]])
    assert df == 3
    assert sd == pytest.approx(((2 + 8) / 3) ** 0.5)


def test_paired_bootstrap_pairs_by_question(tmp_path):
    def run(name, scores):
        d = tmp_path / name
        d.mkdir()
        d.joinpath("summary.jsonl").write_text(
            "\n".join(json.dumps({"scenario_id": k, "closeness": v}) for k, v in scores.items()))
        return d

    result = na.paired_bootstrap([run("c", {1: 0.9, 2: 0.5, 3: 0.4})],
                                 [run("r", {3: 0.4, 1: 0.5, 2: 0.5, 4: 1.0})], reps=200)
    assert result["questions"] == 3
    assert result["mean_delta"] == pytest.approx(0.4 / 3)
    assert (result["wins"], result["losses"]) == (1, 0)


def test_paired_table_uses_only_complete_comparisons(tmp_path):
    label, cand, ref = na.COMPARISONS[0]
    for i, run_id in enumerate((*cand, *ref)):
        (tmp_path / run_id).mkdir()
        (tmp_path / run_id / "summary.jsonl").write_text(
            json.dumps({"scenario_id": 1, "closeness": 1.0 if run_id in cand else 0.5}))
    rows = na.paired_table(tmp_path)
    assert [r["comparison"] for r in rows] == [label]
    assert rows[0]["mean_delta"] == pytest.approx(0.5)
