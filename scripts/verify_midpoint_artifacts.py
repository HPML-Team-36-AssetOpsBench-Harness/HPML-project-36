"""Check committed midpoint summaries offline; never open proprietary inputs."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'docs/experiments/2026-11-midpoint'
GPU = ROOT / 'profiling/qwen/results-20261114'
IDS = set(range(1, 66)) - {62}
RECOVERY = {6, 13, 29, 30, 31, 32, 39, 40, 41, 42, 47, 49, 56, 57, 59, 60, 65}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def truth(value):
    require(value in ('True', 'False'), 'Unexpected boolean serialization')
    return value == 'True'


def verify():
    checked = 0
    for folder in (BUNDLE, GPU):
        entries = (folder / 'SHA256SUMS').read_text().splitlines()
        listed = set()
        for entry in entries:
            digest, name = entry.split('  ', 1)
            path = (folder / name).resolve()
            require(path.is_relative_to(folder.resolve()), 'Checksum path escapes bundle')
            require(name not in listed, 'Duplicate checksum entry')
            listed.add(name)
            require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, f'Hash mismatch: {name}')
            checked += 1
        actual = {str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file() and p.name != 'SHA256SUMS'}
        require(listed == actual, 'Checksum index does not cover the complete bundle')

    baseline = read_csv(BUNDLE / 'api-baseline/scenario-metrics.csv')
    combined = read_csv(BUNDLE / 'completion-recovery/scenario-metrics.csv')
    require(len(baseline) == len(combined) == 64, 'Expected64 scenario rows')
    require({int(r['scenario_id']) for r in baseline} == {int(r['scenario_id']) for r in combined} == IDS, 'Inventory mismatch')
    require(Counter(r['status'] for r in baseline) == {'completed': 47, 'timeout': 15, 'agent_error': 2}, 'Original statuses changed')
    failed = {int(r['scenario_id']) for r in baseline if r['status'] != 'completed'}
    retry = [r for r in combined if r['cohort'] == 'completion_recovery']
    require(failed == {int(r['scenario_id']) for r in retry} == RECOVERY, 'Recovery cohort mismatch')
    require(all(r['status'] == 'completed' for r in combined), 'Combined execution status mismatch')
    require(all(truth(r['finish_called']) and truth(r['nonempty_answer']) for r in combined), 'Missing completion evidence flag')
    require(all(r['evaluator_passed'] in ('', 'False') for r in baseline if r['status'] != 'completed'), 'Failed original run has a passing score')
    require(sum(truth(r['evaluator_passed']) for r in baseline if r['status'] == 'completed') == 5, 'Original upstream score changed')
    require(all(r['strict_text_exact_match'] in ('', 'False') for r in baseline if r['status'] != 'completed'), 'Failed original run has a text match')
    require(sum(truth(r['strict_text_exact_match']) for r in baseline if r['status'] == 'completed') == 4, 'Original text score changed')
    require(sum(truth(r['evaluator_passed']) for r in combined) == 6, 'Combined upstream score mismatch')
    require(sum(truth(r['strict_text_exact_match']) for r in combined) == 5, 'Combined text score mismatch')
    original_by_id = {int(r['scenario_id']): r for r in baseline}
    for row in combined:
        sid = int(row['scenario_id'])
        require(int(row['timeout_seconds']) == (1800 if sid in RECOVERY else 600), 'Budget/cohort mismatch')
        if sid not in RECOVERY:
            old = original_by_id[sid]
            require(row['evaluator_passed'] == old['evaluator_passed'] and row['strict_text_exact_match'] == old['strict_text_exact_match'], 'Original score replaced')
            require(math.isclose(float(row['elapsed_seconds']), float(old['elapsed_seconds']), abs_tol=1e-8), 'Original timing replaced')
    require({int(r['scenario_id']) for r in retry if float(r['elapsed_seconds']) > 600} == {6, 47, 56, 60}, 'Long-running IDs mismatch')
    summary = read_json(BUNDLE / 'completion-recovery/summary.json')
    require(summary['combined'] == {'scenarios': 64, 'completed_with_finish_and_nonempty_answer': 64, 'evaluator_passed': 6, 'strict_text_passed': 5}, 'Combined summary mismatch')
    require(math.isclose(statistics.mean(float(r['elapsed_seconds']) for r in retry), summary['recovery']['elapsed_mean_seconds']), 'Recovery mean mismatch')
    for name in ('api-baseline/selection.json', 'completion-recovery/combined-selection.json'):
        selection = read_json(BUNDLE / name)['selection']
        require(len(selection) == 64 and {r['scenario_id'] for r in selection} == IDS, 'Evidence index inventory mismatch')

    raw = read_csv(GPU / 'inference_raw.csv')
    groups = defaultdict(list)
    require(len(raw) == 90 and all(r['status'] == 'ok' for r in raw), 'GPU measurements incomplete')
    for row in raw:
        require(int(row['new_tokens_per_request']) == 32 and math.isfinite(float(row['latency_s'])) and float(row['latency_s']) > 0, 'Invalid fixed-work measurement')
        groups[(row['arm'], int(row['context_tokens']), int(row['batch_size']))].append(row)
    expected = {(arm, context, batch) for arm in ('eager_no_cache', 'eager_cache', 'sdpa_cache') for context in (128, 512, 2048) for batch in (1, 4)}
    require(set(groups) == expected, 'GPU configuration mismatch')
    for key, rows in groups.items():
        require(len(rows) == 5 and {int(r['repeat']) for r in rows} == set(range(5)), f'Repeat mismatch: {key}')
    descriptive = read_csv(GPU / 'analysis-descriptive.csv')
    descriptive_keys = [(r['arm'], int(r['context_tokens']), int(r['batch_size'])) for r in descriptive]
    require(len(descriptive_keys) == len(set(descriptive_keys)) == 18 and set(descriptive_keys) == expected, 'GPU descriptive configuration mismatch')
    for row in descriptive:
        key = (row['arm'], int(row['context_tokens']), int(row['batch_size']))
        values = [float(r['latency_s']) for r in groups[key]]
        require(math.isclose(statistics.mean(values), float(row['mean_s'])), 'GPU mean mismatch')
        require(math.isclose(statistics.stdev(values), float(row['sd_s'])), 'GPU SD mismatch')
    source = read_json(GPU.parent / 'HPML_Qwen_GPU_Profiling.ipynb')
    executed = read_json(GPU / 'HPML_Qwen_GPU_Profiling.executed.ipynb')
    require([c['source'] for c in source['cells']] == [c['source'] for c in executed['cells']], 'Executed notebook differs from source')
    code = [c for c in executed['cells'] if c['cell_type'] == 'code']
    require(len(code) == 8 and all(c.get('execution_count') is not None for c in code), 'Incomplete notebook')
    require(not any(o.get('output_type') == 'error' for c in code for o in c.get('outputs', [])), 'Notebook error output')
    return {'checksummed_files': checked, 'original_scenarios': 64, 'recovery_scenarios': 17, 'combined_answers': 64, 'gpu_configurations': 18, 'gpu_samples': 90, 'private_inputs_opened': 0, 'api_calls': 0}


if __name__ == '__main__':
    print(json.dumps(verify(), indent=2))
