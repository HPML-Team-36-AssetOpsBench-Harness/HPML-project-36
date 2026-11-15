import dspy
import json
import pytest

from optimize import qwen_pilot
from optimize.qwen_pilot import instruction_issues


def test_public_smoke_rejects_failed_execution_or_wrong_mode(tmp_path):
    path = tmp_path / 'proof.json'
    proof = dict(public_synthetic_only=True, correct_synthetic_count=True,
                 counted_ids_valid=True, enable_thinking=False, status='returned')
    path.write_text(json.dumps(proof))
    assert qwen_pilot.public_smoke_proof(path)['sha256']
    for key in ('public_synthetic_only', 'correct_synthetic_count', 'counted_ids_valid', 'enable_thinking'):
        path.write_text(json.dumps({**proof, key: not proof[key]}))
        with pytest.raises(ValueError):
            qwen_pilot.public_smoke_proof(path)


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
