import json

from evaluation import score_trajectories as st


def test_load_runs_reads_nested_trajectories(tmp_path):
    rep = tmp_path / "rep0" / "stirrup_agent" / "model"
    rep.mkdir(parents=True)
    record = {"scenario_id": "7", "answer": "12", "runner": "stirrup-agent", "model": "m",
              "trajectory": {"turns": [{"input_tokens": 10, "output_tokens": 2, "tool_calls": [{}, {}]},
                                       {"input_tokens": 5, "output_tokens": 1, "tool_calls": []}]}}
    (rep / "stirrup_agent_7.json").write_text(json.dumps(record))
    (rep / "stirrup_agent_8.json").write_text(json.dumps(record | {"scenario_id": "8"}))
    runs = st.load_runs([tmp_path / "rep0"], ids={"7"})
    assert runs == [{"scenario_id": "7", "rep": 0, "answer": "12", "input_tokens": 15, "output_tokens": 3,
                     "tool_calls": 2, "turns": 2, "model": "m", "runner": "stirrup-agent"}]


def test_report_means():
    recs = [{"scenario_id": "1", "rep": r, "closeness": c, "strict": c == 1.0, "within_1": c, "input_tokens": 1,
             "output_tokens": 1, "model": "m", "runner": "stirrup-agent"} for r, c in ((0, 1.0), (1, 0.5))]
    text = st.report("x", recs, 2)
    assert "Mean closeness: 0.750 over 1 scenarios (per run: 1.000, 0.500)" in text
