import dspy

from optimize import qwen_pilot
from optimize.qwen_pilot import instruction_issues


def test_rejects_target_counts_and_ids_but_allows_general_rules():
    assert instruction_issues('For scenario 12, return 17.', {'17'}) == ['scenario_identifier', 'training_target_literal']
    assert instruction_issues('Count WO12345.', set()) == ['record_identifier']
    assert instruction_issues('Compute the count from rows; use 0 or 1 as Boolean values.', {'0', '1', '17'}) == []


def test_validation_reference_values_are_not_reflection_feedback(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen_pilot, 'official_scores', lambda pairs, **kwargs: [{
        'strict_exact_match_accuracy': 0.0,
        'details': [{'key': 'synthetic', 'gold_value': '17', 'model_value': '34', 'exact': False}],
    }])
    metric = qwen_pilot.make_metric(tmp_path / 'metric.jsonl', {'1'})
    pred = dspy.Prediction(answer='synthetic')
    validation = metric(dspy.Example(scenario_id='5', answer='synthetic'), pred)
    assert 'expected' not in validation.feedback and '17' not in validation.feedback
    training = metric(dspy.Example(scenario_id='1', answer='synthetic'), pred)
    assert 'expected 17' in training.feedback
