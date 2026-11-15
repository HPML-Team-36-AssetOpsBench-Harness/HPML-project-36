"""Bounded, private-output H1/GEPA pilot reusing the teammate's label-once design."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import time
import traceback

import dspy
from dspy.teleprompt.gepa import InstructionProposer
from gepa.utils.stop_condition import MaxCandidateProposalsStopper

from common import budget
from common.lm import make_lm
from common.paths import REPO_ROOT, out_dir, assetopsbench_dir
from evaluation.aob_scorer import official_scores
from evaluation.scenario import SPLITS_FILE, load_scenario, load_split, read_splits
from evaluation.score import summarize
from harness.label_once import LabelOnceProgram
from harness.records import load_records
from harness.tagging import tag_all, tags_path

TASK_MODEL = 'tokenrouter/qwen/qwen3.8-max'
REFLECTION_MODEL = 'tokenrouter/openai/gpt-5.4-mini'
TRAIN_IDS = ['1', '10', '31', '36', '44', '51', '54']


def save(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temp.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status(**fields) -> None:
    print('HPML_STATUS ' + json.dumps(fields), flush=True)


def public_smoke_proof(path: Path) -> dict:
    proof = json.loads(path.read_text())
    if not all(proof.get(key) is True for key in (
        'public_synthetic_only', 'correct_synthetic_count', 'counted_ids_valid'
    )) or proof.get('enable_thinking') is not False or proof.get('status') != 'returned':
        raise ValueError('Public execution smoke did not pass in thinking-off mode')
    return {'sha256': digest(path), 'result': proof}


def instruction_issues(text: str, training_numbers: set[str]) -> list[str]:
    """Conservative train-only memorization filter; never consult test answers."""
    issues = []
    if re.search(r'\bWO\d{4,}\b|\b[A-Z]{3}\d{5}\b', text):
        issues.append('record_identifier')
    if re.search(r'\bscenario\s*[_#:-]?\s*\d+', text, re.I):
        issues.append('scenario_identifier')
    from decimal import Decimal
    numbers = {str(Decimal(m.replace(',', '')).normalize()) for m in re.findall(r'(?<![\w.])\d[\d,]*(?:\.\d+)?(?!\w)', text)}
    training_numbers = {str(Decimal(n).normalize()) for n in training_numbers}
    if numbers & (training_numbers - {'0', '1'}):
        issues.append('training_target_literal')
    return issues


class PilotProgram(LabelOnceProgram):
    def forward(self, scenario_id: str, question: str):
        with budget.deadline(600):
            return super().forward(scenario_id=scenario_id, question=question)


def make_metric(path: Path, training_ids: set[str]):
    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        scored = summarize(official_scores([(gold.answer, pred.answer)], scenario_ids=[str(gold.scenario_id)])[0])
        row = {'scenario_id': str(gold.scenario_id), 'instruction_hash': pred.get('instruction_hash'),
               'strict': scored['strict'], 'closeness': scored['closeness'], 'within_1': scored['within_1']}
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(row) + '\n')
        # Validation can select candidates; its reference values cannot be reflection feedback.
        feedback = f"Closeness {scored['closeness']:.4f}; strict {scored['strict']}."
        if str(gold.scenario_id) in training_ids:
            feedback += '\n' + '\n'.join(f"{k['key']}: expected {k['gold']}; produced {k['model']}" for k in scored['keys'])
            if pred.get('aggregation_error'):
                feedback += '\nCounting code execution failed.'
            profile = pred.get('counted_profile')
            if profile:
                feedback += '\nCounted-record profile: ' + json.dumps(profile)
        return dspy.Prediction(score=scored['closeness'], feedback=feedback)
    return metric


def run_h1(sid: str, program, lm, folder: Path) -> dict:
    scenario = load_scenario(sid)
    start, before = time.perf_counter(), budget.ACTIVE.used
    error = None
    try:
        with dspy.context(lm=lm):
            prediction = program(scenario_id=sid, question=scenario.question)
        answer = prediction.answer
        error = prediction.get('aggregation_error') or None
        if error:
            answer = ''
        # This private file includes code and counted IDs, never exported to Git.
        save(folder / f'{sid}.prediction.json', dict(prediction))
    except budget.BudgetExceeded:
        raise
    except Exception as exc:
        answer, error = '', type(exc).__name__
        (folder / f'{sid}.error.txt').write_text(traceback.format_exc())
    elapsed = time.perf_counter() - start
    if elapsed > 600:
        answer, error = '', 'scenario_deadline'
    gold = load_scenario(sid, with_answer=True).ground_truth
    scored = summarize(official_scores([(gold, answer)], scenario_ids=[sid])[0])
    row = {'scenario_id': sid, 'status': 'completed' if not error and answer.strip() else 'error',
           'error_type': str(error)[:80] if error else None, 'seconds': elapsed,
           'lm_attempts': budget.ACTIVE.used - before, 'answer': answer,
           **{k: scored[k] for k in ('strict', 'closeness', 'within_1')}}
    save(folder / f'{sid}.result.json', row)
    status(phase='h1', **{k: row[k] for k in ('scenario_id', 'status', 'seconds', 'lm_attempts', 'strict', 'closeness')})
    return row


def examples(ids: list[str]):
    result = []
    for sid in ids:
        scenario = load_scenario(sid, with_answer=True)
        result.append(dspy.Example(scenario_id=sid, question=scenario.question, answer=scenario.ground_truth)
                      .with_inputs('scenario_id', 'question'))
    return result


def rescore_stored(ids: list[str], folder: Path) -> list[dict]:
    """Only selected train/val IDs; preserve original600s failures and scorer ownership."""
    path = REPO_ROOT / 'docs/experiments/2026-11-midpoint/api-baseline/scenario-metrics.csv'
    with path.open(newline='') as stream:
        originals = {row['scenario_id']: row for row in csv.DictReader(stream)}
    selected = json.loads(path.with_name('selection.json').read_text())['selection']
    evidence_hashes = {row['scenario_id']: row['evidence_sha256'] for row in selected}
    runs_root = Path(os.environ['BASELINE_RUNS_DIR']).resolve()
    if runs_root == REPO_ROOT or REPO_ROOT in runs_root.parents:
        raise ValueError('Baseline evidence must be outside the code repo')
    rows, pairs, scored_ids, expected = [], [], [], []
    for sid in ids:
        if sid not in set(load_split('train') + load_split('val')):
            raise PermissionError('Stored test evidence is closed in this pilot')
        old = originals[sid]
        row = {'scenario_id': sid, 'status': old['status'], 'strict': False,
               'closeness': 0.0, 'within_1': 0.0, 'seconds': float(old['elapsed_seconds'])}
        rows.append(row)
        if old['status'] != 'completed':
            continue
        name = old['source_run']
        if Path(name).name != name:
            raise ValueError('Invalid baseline source name')
        evidence = runs_root / name / f'scenario_{sid}/reports/_aggregate.json'
        suffix = f'/{name}/scenario_{sid}/reports/_aggregate.json'
        pinned = [value for key, value in evidence_hashes[int(sid)].items() if key.endswith(suffix)]
        if len(pinned) != 1 or digest(evidence) != pinned[0]:
            raise ValueError('Original baseline evidence hash mismatch')
        native = json.loads(evidence.read_text())['results']
        if len(native) != 1 or str(native[0]['scenario_id']) != sid or native[0]['run_id'] != f'{name}-scenario-{sid}':
            raise ValueError('Baseline scoring ownership mismatch')
        if native[0]['model'].removeprefix('tokenrouter/') != TASK_MODEL.removeprefix('tokenrouter/'):
            raise ValueError('Stored baseline model differs from pilot task model')
        gold = load_scenario(sid, with_answer=True).ground_truth
        pairs.append((gold, native[0]['answer']))
        scored_ids.append(sid)
        expected.append(bool(native[0]['score']['passed']))
        row['evidence_sha256'] = digest(evidence)
    rescored = official_scores(pairs, scenario_ids=scored_ids)
    by_id = {row['scenario_id']: row for row in rows}
    for sid, detail, was_passed in zip(scored_ids, rescored, expected):
        score = summarize(detail)
        if score['strict'] != was_passed:
            raise ValueError('Stored/native upstream pass flag parity failed')
        by_id[sid].update({key: score[key] for key in ('strict', 'closeness', 'within_1')})
    save(folder / 'baseline-rescored.json', rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', required=True)
    parser.add_argument('--tag-batch-size', type=int, default=30)
    parser.add_argument('--tag-model', default=TASK_MODEL)
    parser.add_argument('--prior-ledger', type=Path)
    parser.add_argument('--reuse-probes-from', type=Path)
    parser.add_argument('--reuse-annotation-from', type=Path)
    parser.add_argument('--task-max-tokens', type=int, default=8192)
    parser.add_argument('--disable-task-thinking', action='store_true')
    parser.add_argument('--public-smoke-from', type=Path)
    parser.add_argument('--metric-budget', type=int, default=30)
    parser.add_argument('--reflection-batch-size', type=int, default=2)
    parser.add_argument('--max-proposals', type=int, default=1)
    args = parser.parse_args()
    if args.tag_batch_size <= 0 or args.tag_batch_size > 60:
        raise ValueError('Tag batch size must be1–60')
    if not 1024 <= args.task_max_tokens <= 64000 or args.metric_budget <= 0 or args.reflection_batch_size <= 0 or args.max_proposals <= 0:
        raise ValueError('Invalid generation or optimization budget')
    for reuse in (args.reuse_probes_from, args.reuse_annotation_from, args.public_smoke_from):
        if reuse is not None and not reuse.resolve().is_relative_to(out_dir().resolve()):
            raise ValueError('Reused metadata must belong to this external experiment root')
    smoke_proof = public_smoke_proof(args.public_smoke_from) if args.public_smoke_from else None
    if smoke_proof and (not args.disable_task_thinking or args.task_max_tokens != 8192):
        raise ValueError('Public smoke requires its frozen thinking-off/8192 configuration')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.name):
        raise ValueError('Run name must be a simple identifier')
    split = read_splits()
    train_ids, val_ids = load_split('train'), load_split('val')
    if not set(TRAIN_IDS) <= set(train_ids):
        raise ValueError('Pilot train IDs outside split')
    folder = out_dir() / args.name
    folder.mkdir(exist_ok=False)
    h1_dir = folder / 'h1'
    h1_dir.mkdir()
    ledger = folder / 'lm-attempts.jsonl'
    if args.prior_ledger:
        old_ledger = args.prior_ledger.resolve()
        if not old_ledger.is_relative_to(out_dir().resolve()):
            raise ValueError('Prior ledger must belong to this external experiment root')
        ledger.write_bytes(old_ledger.read_bytes())
    code_files = [p for name in ('common', 'evaluation', 'harness', 'optimize') for p in (REPO_ROOT / name).glob('*.py')]
    image = os.environ.get('HPML_CODE_IMAGE')
    if not image or not image.startswith('sha256:'):
        raise ValueError('Pin HPML_CODE_IMAGE to the verified Docker digest before pilot execution')
    configuration = {'utc': datetime.now(timezone.utc).isoformat(), 'task_model': TASK_MODEL,
                     'tag_model': args.tag_model,
                     'reflection_model': REFLECTION_MODEL, 'train_ids': TRAIN_IDS, 'val_ids': val_ids,
                     'test_run': False, 'call_limit': 96, 'metric_budget': args.metric_budget,
                     'max_proposals': args.max_proposals, 'reflection_batch_size': args.reflection_batch_size,
                     'seed': 0, 'threads': 1, 'max_tokens': args.task_max_tokens, 'temperature': 1.0,
                     'enable_thinking': False if args.disable_task_thinking else 'provider default',
                     'public_smoke': smoke_proof,
                     'question_deadline_seconds': 600, 'split_sha256': digest(SPLITS_FILE),
                     'tag_batch_size': args.tag_batch_size,
                     'tagging_max_tokens': 32000, 'tagging_temperature': 'provider default',
                     'carried_attempts': len(ledger.read_text().splitlines()) if ledger.exists() else 0,
                     'prior_ledger_sha256': digest(args.prior_ledger) if args.prior_ledger else None,
                     'code_image': image,
                     'code_hashes': {str(p.relative_to(REPO_ROOT)): digest(p) for p in code_files},
                     'knowledge_hashes': {p.name: digest(p) for p in (REPO_ROOT / 'knowledge').glob('*.md')},
                     'external_scorer_hashes': {name: digest(assetopsbench_dir() / 'src/evaluation' / name)
                         for name in ('scorers/static_json.py', 'models.py', 'loader.py')}}
    save(folder / 'config.json', configuration)
    budget.ACTIVE = budget.CallBudget(96, ledger)
    try:
        # Synthetic scorer check uses no private input or model call.
        parity = official_scores([('{"a": 10, "b": 20}', '{"a": 10, "b": 20}'),
                                  ('{"a": 10, "b": 20}', '{"a": 11, "b": 20}')])
        if not summarize(parity[0])['strict'] or summarize(parity[1])['strict']:
            raise RuntimeError('Synthetic upstream scoring parity failed')
        save(folder / 'scorer-parity.json', parity)
        status(phase='scorer_parity', status='passed', calls=budget.ACTIVE.used)
        baseline = rescore_stored(TRAIN_IDS + val_ids, folder)
        status(phase='baseline_rescore', status='passed', scenarios=len(baseline), calls=budget.ACTIVE.used)
        for model in (TASK_MODEL, REFLECTION_MODEL):
            name = 'task-probe.json' if model == TASK_MODEL else 'reflection-probe.json'
            if args.reuse_probes_from:
                source = args.reuse_probes_from / name
                old = json.loads(source.read_text())
                if old['model'] != model or not old.get('nonempty_text'):
                    raise ValueError('Reused connectivity probe is not valid for the model')
                save(folder / name, {**old, 'reused_source_sha256': digest(source)})
                continue
            # Installed DSPy requires >=16000 at construction for OpenAI reasoning models.
            maximum = 16000 if model == REFLECTION_MODEL else 256
            probe = make_lm(model, temperature=1.0, max_tokens=maximum, timeout=60)
            response = probe('Return only OK.')
            text_present = any(bool((x.get('text') if isinstance(x, dict) else x) or '') for x in response)
            save(folder / ('task-probe.json' if model == TASK_MODEL else 'reflection-probe.json'),
                 {'model': model, 'response_returned': bool(response), 'successful_calls': probe.calls,
                  'nonempty_text': text_present, 'configured_max_tokens': maximum,
                  'input_tokens': probe.input_tokens, 'output_tokens': probe.output_tokens})
            status(phase='connection_probe', model=model, status='returned', calls=budget.ACTIVE.used,
                   nonempty_text=text_present)
        records = load_records('1')
        if len(records) != 1076 or len({r['wonum'] for r in records}) != 1076:
            raise RuntimeError('Expected1076 unique work-order records')
        save(folder / 'record-snapshot.json', {'count': len(records), 'sha256': hashlib.sha256(
            json.dumps(sorted(records, key=lambda r: r['wonum']), sort_keys=True).encode()).hexdigest()})
        start = time.perf_counter()
        annotation_before = budget.ACTIVE.used
        tag_file = Path(tags_path('1', args.tag_model))
        cache_hit = tag_file.exists()
        old_annotation = None
        if args.reuse_annotation_from:
            old_annotation = json.loads(args.reuse_annotation_from.read_text())
            if not cache_hit or digest(tag_file) != old_annotation['tag_sha256']:
                raise ValueError('Frozen annotation cache missing or changed; no retagging allowed')
            if old_annotation['records'] != 1076 or old_annotation['tags'] != 1076:
                raise ValueError('Invalid cold annotation coverage')
            frozen = json.loads(tag_file.read_text())
            if frozen['model'] != args.tag_model:
                raise ValueError('Frozen annotation model mismatch')
            tags = frozen['tags']
        else:
            tags = tag_all('1', args.tag_model, batch_size=args.tag_batch_size, threads=1)
        if set(tags) != {r['wonum'] for r in records}:
            raise RuntimeError('Incomplete tag coverage')
        annotation = {'seconds': time.perf_counter() - start, 'records': len(records),
                      'tags': len(tags), 'tag_sha256': digest(tag_file),
                      'lm_attempts': budget.ACTIVE.used - annotation_before,
                      'cumulative_lm_attempts': budget.ACTIVE.used, 'cache_hit': cache_hit}
        if args.reuse_annotation_from:
            annotation['cold_annotation_metadata'] = old_annotation
            annotation['cold_annotation_metadata_sha256'] = digest(args.reuse_annotation_from)
        cached = json.loads(tag_file.read_text())
        annotation['reported_usage'] = {key: cached.get(key) for key in ('calls', 'input_tokens', 'output_tokens', 'reasked')}
        save(folder / 'annotation.json', annotation)
        status(phase='annotation', status='complete', **annotation)
        record_hash = json.loads((folder / 'record-snapshot.json').read_text())['sha256']
        for sid in TRAIN_IDS + val_ids:
            other = load_records(sid)
            current = hashlib.sha256(json.dumps(sorted(other, key=lambda r: r['wonum']), sort_keys=True).encode()).hexdigest()
            if current != record_hash or Path(tags_path(sid, args.tag_model)) != tag_file:
                raise RuntimeError('Scenario does not share the frozen record/tag snapshot; no retagging allowed')
        status(phase='input_freeze', status='verified', scenarios=len(TRAIN_IDS + val_ids))
        task_options = {'extra_body': {'enable_thinking': False}} if args.disable_task_thinking else {}
        task_lm = make_lm(TASK_MODEL, temperature=1.0, max_tokens=args.task_max_tokens, **task_options)
        dspy.configure(lm=task_lm)
        seed = PilotProgram(tag_model=args.tag_model)
        if smoke_proof is None:
            smoke = run_h1('1', seed, task_lm, h1_dir)
            if smoke['status'] != 'completed':
                raise RuntimeError('Training smoke did not return an executable answer')
        h1 = [run_h1(sid, seed, task_lm, h1_dir) for sid in val_ids]
        save(folder / 'h1-validation.json', h1)
        trainset, valset = examples(TRAIN_IDS), examples(val_ids)
        # Only train reference values are used to reject instruction memorization.
        forbidden = set()
        for example in trainset:
            for item in official_scores([(example.answer, example.answer)])[0].get('details', []):
                text = str(item['gold_value']).replace(',', '')
                if text.isdigit():
                    forbidden.add(text)
        proposer = InstructionProposer(additional_instructions=(
            'Write transferable rules only. Never quote a scenario ID, work-order ID, asset ID, '
            'training answer, target count, or a question-to-number lookup. Do not include numeric '
            'examples copied from feedback. Counting must remain computed from records.'))
        rejection_log = []
        def guarded_proposer(candidate, reflective_dataset, components_to_update):
            proposed = proposer(candidate=candidate, reflective_dataset=reflective_dataset,
                                components_to_update=components_to_update)
            for key, text in list(proposed.items()):
                issues = instruction_issues(text, forbidden)
                if issues:
                    rejection_log.append({'component': key, 'issues': issues,
                                          'proposal_sha256': hashlib.sha256(text.encode()).hexdigest()})
                    proposed[key] = candidate[key]
            return proposed
        reflection_lm = make_lm(REFLECTION_MODEL, temperature=1.0, max_tokens=16000)
        optimizer = dspy.GEPA(metric=make_metric(folder / 'metric-log.jsonl', set(TRAIN_IDS)),
                              max_metric_calls=args.metric_budget, reflection_minibatch_size=args.reflection_batch_size,
                              reflection_lm=reflection_lm, instruction_proposer=guarded_proposer,
                              num_threads=1, seed=0, use_merge=False, track_stats=True,
                              log_dir=str(folder / 'gepa'), track_best_outputs=True,
                              gepa_kwargs={'stop_callbacks': [MaxCandidateProposalsStopper(args.max_proposals),
                                  lambda state: budget.ACTIVE.used >= budget.ACTIVE.limit]})
        status(phase='gepa', status='starting', calls=budget.ACTIVE.used)
        start = time.perf_counter()
        optimized = optimizer.compile(seed, trainset=trainset, valset=valset)
        if digest(tag_file) != annotation['tag_sha256']:
            raise RuntimeError('Tag cache changed during optimization')
        if any(digest(assetopsbench_dir() / 'src/evaluation' / name) != value
               for name, value in configuration['external_scorer_hashes'].items()):
            raise RuntimeError('Upstream scorer changed during optimization')
        if any(digest(REPO_ROOT / 'knowledge' / name) != value
               for name, value in configuration['knowledge_hashes'].items()):
            raise RuntimeError('Public reference changed during optimization')
        final_issues = instruction_issues(optimized.write_code.predict.signature.instructions, forbidden)
        if final_issues:
            raise RuntimeError('Selected instruction failed memorization guard')
        optimized.save(str(folder / 'program.json'))
        save(folder / 'rejected-proposals.json', rejection_log)
        details = optimized.detailed_results
        scores = list(details.val_aggregate_scores)
        result = {'status': 'completed', 'test_run': False, 'task_model': TASK_MODEL,
                  'tag_model': args.tag_model,
                  'reflection_model': REFLECTION_MODEL, 'lm_attempts': budget.ACTIVE.used,
                  'h1_validation': {'n': len(h1), 'completed': sum(r['status'] == 'completed' for r in h1),
                                    **{k: sum(r[k] for r in h1) / len(h1) for k in ('strict', 'closeness', 'within_1')}},
                  'gepa_seconds': time.perf_counter() - start,
                  'candidate_validation_scores': scores, 'candidate_count': len(scores),
                  'actual_gepa_metric_calls': details.total_metric_calls,
                  'full_validation_evaluations': details.num_full_val_evals,
                  'selected_candidate_index': details.best_idx,
                  'candidate_validation_subscores': details.val_subscores,
                  'selected_validation_closeness': max(scores),
                  'seed_instruction_hash': seed.instruction_hash(),
                  'selected_instruction_hash': optimized.instruction_hash(),
                  'program_sha256': digest(folder / 'program.json'),
                  'tag_sha256': annotation['tag_sha256'], 'rejected_proposals': len(rejection_log),
                  'annotation': annotation, 'task_usage': {'calls': task_lm.calls,
                      'input_tokens': task_lm.input_tokens, 'output_tokens': task_lm.output_tokens},
                  'reflection_usage': {'calls': reflection_lm.calls,
                      'input_tokens': reflection_lm.input_tokens, 'output_tokens': reflection_lm.output_tokens}}
        save(folder / 'result.json', result)
        status(phase='complete', **result)
    except Exception as exc:
        save(folder / 'failure.json', {'error_type': type(exc).__name__, 'lm_attempts': budget.ACTIVE.used})
        (folder / 'failure.traceback.txt').write_text(traceback.format_exc())
        status(phase='failed', error_type=type(exc).__name__, lm_attempts=budget.ACTIVE.used)
        raise
    finally:
        budget.ACTIVE = None


if __name__ == '__main__':
    main()
