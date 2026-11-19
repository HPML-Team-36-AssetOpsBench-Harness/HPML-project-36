"""Offline checks for the code-writer seed and the reflection model's actual inputs."""

import json
import sys

import dspy
import pytest
from dspy.teleprompt.gepa.gepa_utils import DspyAdapter
from dspy.utils.dummies import DummyLM

from harness import label_once, run
from optimize import run_gepa as gepa


def test_frozen_seed_matches_explicit_baseline(monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "baseline", "--split", "train", "--program", "label_once", "--name", "fake",
        "--task-model", "dummy", "--tags-file", "synthetic-cache", "--explore-rounds", "2",
        "--scheme-examples", "--robust-code", "--rewrite-zero-once", "--tag-check", "--max-tokens", "32000",
    ])
    baseline = run.make_program(run._args())
    seed = label_once.LabelOnceProgram.fixed("dummy", tags_file="synthetic-cache", robust_code=True, rewrite_zero_once=True)
    assert seed.instruction_hash() == baseline.instruction_hash()
    for key in ("explore_rounds", "review_rounds", "tag_check", "code_guidelines",
                "scheme_examples", "term_report", "tags_file", "tag_model", "counting_rules",
                "dictionary_model", "dictionary_edits", "robust_code", "rewrite_zero_once"):
        assert getattr(seed, key) == getattr(baseline, key)
    assert gepa.WRITER in dict(seed.named_predictors())
    assert gepa.select_writer(None, [], [], 0, {}) == [gepa.WRITER]

    monkeypatch.setattr(label_once, "load_records", lambda sid: [])
    monkeypatch.setattr(label_once, "load_tags_file", lambda path: {})
    code = "def aggregate(rows): return {'answer': sum(len(r['relations']) for r in rows), 'counted_ids': []}"
    histories = []
    for program in (baseline, seed):
        lm = DummyLM([{"exploration_code": "print(len(rows))"}, {"exploration_code": ""},
                      {"reasoning": "count", "aggregation_code": code}, {"reasoning": "still zero", "aggregation_code": code}])
        with dspy.context(lm=lm, adapter=gepa.StaticFirstAdapter()):
            prediction = program(scenario_id="synthetic", question="Return one integer.")
        assert (prediction.answer, prediction.counted_ids, prediction.aggregation_error) == ("0", [], "")
        histories.append([entry["messages"] for entry in lm.history])
    assert len(histories[0]) == 4 and histories[0] == histories[1]


def test_reflection_receives_only_train_categories(tmp_path, monkeypatch):
    metric = gepa.make_metric(tmp_path / "metric.jsonl", ["train"], [], seed_hash="seed")
    train = dspy.Example(scenario_id="train", question="PRIVATE-question", answer="PRIVATE-key")
    valid = dspy.Example(scenario_id="valid", question="PRIVATE-validation", answer="PRIVATE-key")
    failure = dspy.Prediction(instruction_hash="seed", code="", answer="", aggregation_error="PRIVATE-error", counted_ids=[])
    zero = dspy.Prediction(instruction_hash="seed", code="PRIVATE-code", answer="0", counted_ids=[], counted_profile={"words": ["PRIVATE-note"]})
    failed = metric(train, failure)
    assert failed.score == 0 and failed.feedback == gepa.OUTCOMES["execution_failed"]

    def score(pairs):
        assert pairs == [("PRIVATE-key", "0")]
        return [{"strict_exact_match_accuracy": 1, "details": [{"gold_value": 0, "model_value": 0}]}]

    monkeypatch.setattr(gepa, "official_scores", score)
    assert metric(train, zero).score == 1
    validation = metric(valid, zero)
    assert validation.score == 1 and validation.feedback == ""
    def record(feedback):
        return {"Inputs": {"question": "PRIVATE-question"}, "Generated Outputs": "PRIVATE-code", "Feedback": feedback}

    lm = DummyLM([{"rule_ids": "filter"}])
    adapter = DspyAdapter(label_once.LabelOnceProgram.fixed("dummy"), metric, {}, reflection_lm=lm,
                          custom_instruction_proposer=gepa.propose_writer)
    candidate = {gepa.WRITER: "seed"}
    records = [record(validation.feedback), record("PRIVATE-DSPy-parse-failure")]
    def propose():
        return adapter.propose_new_texts(candidate, {gepa.WRITER: records}, [gepa.WRITER])

    assert propose() == candidate and not lm.history
    records.extend([record(failed.feedback), record(metric(train, zero).feedback)])
    assert propose()[gepa.WRITER].endswith(gepa.COUNTING_RULES["filter"])
    messages = str(lm.history[0]["messages"])
    assert gepa.OUTCOMES["execution_failed"] in messages and gepa.OUTCOMES["correct"] in messages
    assert "PRIVATE" not in messages

    def broken_scorer(pairs):
        raise RuntimeError("scorer unavailable")

    monkeypatch.setattr(gepa, "official_scores", broken_scorer)
    with pytest.raises(RuntimeError, match="scorer unavailable"):
        metric(train, zero)


@pytest.mark.parametrize("scorer_unavailable", [False, True])
def test_entrypoint_compiles_with_only_synthetic_train_feedback(monkeypatch, tmp_path, scorer_unavailable):
    from types import SimpleNamespace

    code = "def aggregate(rows): return {'answer': sum(len(r['relations']) for r in rows), 'counted_ids': []}"
    task = DummyLM([{"exploration_code": ""}, {"reasoning": "PRIVATE-code", "aggregation_code": code},
                    {"reasoning": "still zero", "aggregation_code": code}] * 50)
    reflection = DummyLM([{"rule_ids": "group"}] * 10)
    for lm in (task, reflection):
        lm.calls = lm.input_tokens = lm.output_tokens = 0
    monkeypatch.setattr(gepa, "make_lm", lambda model, **kw: {"task": task, "reflect": reflection}[model])
    monkeypatch.setattr(gepa, "out_dir", lambda: tmp_path)
    monkeypatch.setattr(gepa, "load_split", lambda split: {"train": ["T"], "val": ["V"]}[split])
    monkeypatch.setattr(gepa, "load_scenario", lambda sid, **kw: SimpleNamespace(
        question=f"PRIVATE-{sid} Return one integer.", ground_truth="PRIVATE-gold"))
    monkeypatch.setattr(gepa, "load_records", lambda sid: [])
    monkeypatch.setattr(label_once, "load_records", lambda sid: [])
    cache = tmp_path / "tags.json"
    cache.write_text(json.dumps({"tags": {}}))
    monkeypatch.setattr(gepa, "official_scores", lambda pairs: [
        {"details": [{"gold_value": 1, "model_value": 0}]} for _ in pairs])
    monkeypatch.setattr(sys, "argv", [
        "gepa", "--train-ids", "T", "--task-model", "task", "--reflection-model", "reflect",
        "--name", "synthetic", "--tags-file", str(cache), "--threads", "1", "--max-metric-calls", "5",
    ])
    with dspy.context(lm=task, adapter=gepa.StaticFirstAdapter()):
        monkeypatch.setattr(dspy, "configure", lambda **kw: None)
        if scorer_unavailable:
            def unavailable(pairs):
                raise RuntimeError("synthetic scoring outage")

            monkeypatch.setattr(gepa, "official_scores", unavailable)
            with pytest.raises(RuntimeError):
                gepa.main()
            assert not list(tmp_path.glob("*/program.json"))
            assert not list(tmp_path.glob("*/result.json"))
            return
        gepa.main()

    assert reflection.history
    for call in reflection.history:
        messages = str(call["messages"])
        assert gepa.OUTCOMES["answer_mismatch"] in messages and "PRIVATE" not in messages
    result_file, = tmp_path.glob("*/result.json")
    result = json.loads(result_file.read_text())
    records = [json.loads(line) for line in result_file.with_name("train_rollouts.jsonl").read_text().splitlines()]
    assert {r["arm"] for r in records} == {"seed", "candidate"}
    assert all(r["scenario_id"] == "T" and r["code"] == code and r["answer"] == "0" for r in records)
    assert result["selected"] == "seed"
    assert [p["scenario_id"] for p in result["validation_pairs"]] == ["V"]
    monkeypatch.setattr(sys, "argv", ["baseline", "--program", "label_once", "--task-model", "task",
        "--name", "reload", "--split", "train", "--max-tokens", "32000", "--scheme-examples", "--tag-check",
        "--robust-code", "--rewrite-zero-once", "--explore-rounds", "2", "--tags-file", str(cache),
        "--program-file", str(result_file.with_name("program.json"))])
    args = run._args()
    restored = run.make_program(args)
    args.robust_code = False
    with pytest.raises(ValueError, match="configuration differs"):
        run.make_program(args)
    assert restored.instruction_hash() == result["seed_instruction_hash"]


@pytest.mark.parametrize("contents", [
    None, "{", "[]", "{}", '{"tags":[]}', '{"tags":{"row":null}}',
    '{"tags":{"row":{}}}', '{"tags":{}, "spent":{}}',
])
def test_bad_cache_stops_before_evaluation(monkeypatch, tmp_path, contents):
    cache = tmp_path / "tags.json"
    if contents is not None:
        cache.write_text(contents)
    monkeypatch.setattr(sys, "argv", [
        "gepa", "--train-ids", "T", "--task-model", "dummy", "--reflection-model", "dummy",
        "--name", "synthetic", "--tags-file", str(cache), "--max-metric-calls", "5",
    ])
    monkeypatch.setattr(gepa, "load_split", lambda split: {"train": ["T"], "val": ["V"]}[split])

    def unexpected(*args, **kwargs):
        pytest.fail("bad cache reached data loading, model setup, evaluation or scoring")

    for name in ("load_records", "out_dir", "make_lm", "official_scores"):
        monkeypatch.setattr(gepa, name, unexpected)
    monkeypatch.setattr(dspy, "GEPA", unexpected)
    with pytest.raises(SystemExit, match="Invalid --tags-file"):
        gepa.main()


def test_cache_shape_and_freshness(tmp_path):
    from harness.tagging import parse_note

    cache = tmp_path / "tags.json"
    row = parse_note({"entities": [["motor", "PhysicalObject"], ["repair", "Repair"]],
                      "relations": [[1, "hasPatient", 0]]}, set())
    def save():
        cache.write_text(json.dumps({"tags": {"row": row}}))

    save()
    label_once.check_tags_file(str(cache))
    row["relations"][0]["head"]["kind"] = "unknown"
    save()
    with pytest.raises(ValueError, match="relation head"):
        label_once.check_tags_file(str(cache))
    row["relations"] = []
    row["objects"][0]["class"] = []
    save()
    with pytest.raises(ValueError, match="entity"):
        label_once.check_tags_file(str(cache))
    cache.unlink()
    with pytest.raises(FileNotFoundError):
        label_once.check_tags_file(str(cache))


def test_pre_relation_cache_is_still_valid(tmp_path):
    row = {kind: [] for kind in label_once.KINDS}
    row["objects"] = [{"class": "PhysicalObject", "text": "motor"}]
    cache = tmp_path / "legacy.json"
    cache.write_text(json.dumps({"tags": {"row": row}}))
    label_once.check_tags_file(str(cache))


@pytest.mark.parametrize(("scores", "promote"), [([0.8, 0.6], True), ([0.5, 0.5], False),
                                                   ([1.0, 0.0], False), ([0.4, 0.4], False)])
def test_validation_selects_only_a_strict_mean_gain(scores, promote):
    class Arm:
        def __init__(self, name, values):
            self.name, self.values = name, iter(values)
        def instruction_hash(self):
            return self.name
        def __call__(self, scenario_id):
            score = next(self.values)
            return dspy.Prediction(score=score, strict=(score == 1))

    seed = Arm("seed", [0.5, 0.5])
    candidate = Arm("candidate", scores)
    examples = [dspy.Example(scenario_id=i).with_inputs("scenario_id") for i in ("a", "b")]
    selected, pairs = gepa.compare_on_validation(seed, candidate, examples, lambda ex, p: p)
    assert (selected is candidate) == promote
    assert [p["scenario_id"] for p in pairs] == ["a", "b"]


@pytest.mark.parametrize("selection", ["filter, group, deduplicate", "filter, return only one number", "keep"])
def test_only_known_rules_can_change_the_seed(selection):
    seed = label_once.LabelOnceProgram.fixed("dummy").write_code.predict.signature.instructions
    candidate = {gepa.WRITER: seed}
    records = {gepa.WRITER: [{"Feedback": gepa.OUTCOMES["answer_mismatch"]}]}
    with dspy.context(lm=DummyLM([{"rule_ids": selection}]), adapter=gepa.StaticFirstAdapter()):
        proposed = gepa.propose_writer(candidate, records, [gepa.WRITER])[gepa.WRITER]
    expected = [seed, *gepa.COUNTING_RULES.values()] if selection.startswith("filter, group") else [seed]
    assert proposed == "\n".join(expected)


def test_training_archive_keeps_both_final_programs_even_on_regression(tmp_path, monkeypatch):
    path = tmp_path / "metric.jsonl"
    metric = gepa.make_metric(path, ["scalar", "groups"], [], seed_hash="s")
    def scorer(pairs):
        key, answer = pairs[0]
        match = key == answer
        return [{"strict_exact_match_accuracy": int(match),
                 "details": [{"gold_value": 1, "model_value": int(match)}]}]
    monkeypatch.setattr(gepa, "official_scores", scorer)
    expected = []
    for sid, correct, wrong in [("scalar", "3", "0"), ("groups", '{"repair": 3}', '{"repair": 0}')]:
        ex = dspy.Example(scenario_id=sid, answer=correct)
        for h, answer in [("s", correct), ("c", wrong), ("c", wrong)]:
            code = f"def aggregate(rows): return {{'answer': {answer}, 'counted_ids': []}}"
            pred = dspy.Prediction(instruction_hash=h, code=code, first_answer="PRIVATE-first", answer=answer)
            result = metric(ex, pred)
            assert metric(ex, pred, pred_name=gepa.WRITER).feedback == result.feedback
            expected.append((sid, h, "seed" if h == "s" else "candidate", code, answer, result.score))
        assert metric(dspy.Example(scenario_id="validation", answer=correct), pred).feedback == ""
    records = [json.loads(line) for line in path.with_name("train_rollouts.jsonl").read_text().splitlines()]
    assert [(r["scenario_id"], r["instruction_hash"], r["arm"], r["code"], r["answer"], r["closeness"])
            for r in records] == expected
    assert [r["closeness"] for r in records] == [1, 0, 0, 1, 0, 0]
    assert "PRIVATE-first" not in str(records)


def test_training_archive_write_failure_invalidates_run(tmp_path):
    errors = []
    metric = gepa.make_metric(tmp_path / "metric.jsonl", ["T"], errors, seed_hash="s")
    tmp_path.joinpath("train_rollouts.jsonl").mkdir()
    pred = dspy.Prediction(instruction_hash="s", code="broken", answer="", aggregation_error="failed")
    with pytest.raises(OSError) as exc:
        metric(dspy.Example(scenario_id="T"), pred)
    assert errors == [exc.value]
