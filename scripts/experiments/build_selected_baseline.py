"""Select first uninterrupted attempts, including valid failures, with provenance."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import pandas as pd
from summarize_api_baseline import summarize


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def first_clean(candidates: list) -> dict:
    ordered = sorted(candidates, key=lambda x: datetime.fromisoformat(x['started_utc']))
    for item in ordered:
        if item['finished'] and not item['environment_affected']:
            return item  # Never inspect answer, score or success/failure here.
    raise RuntimeError('No uninterrupted terminal attempt available')


def checked_audit(root: Path, ids: list[int]) -> dict:
    audit = json.loads((root / 'environment-timing-audit.v2.json').read_text())
    assert len(audit['attempts']) == len(ids), 'Duplicate or missing audit rows'
    by_id = {x['scenario_id']: x for x in audit['attempts']}
    assert len(by_id) == len(ids) and set(by_id) == set(ids), 'Incomplete timing audit'
    for sid in ids:
        path = root / f'scenario_{sid}/result.json'
        result = json.loads(path.read_text())
        timing = by_id[sid]
        assert timing['attempt_finished'] and result['scenario_id'] == sid
        assert result['status'] in {'completed','timeout','agent_error','setup_error','scoring_error'}
        assert result['started_utc'] == timing['started_utc']
        assert datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat() == timing['observed_result_mtime_utc'], 'Result timestamp changed after audit'
    assert audit['affected_scenario_ids'] == sorted(sid for sid, x in by_id.items() if x['environment_affected'])
    return by_id


def build(original: Path, recovery: Path, output: Path) -> tuple:
    original, recovery, output = original.resolve(), recovery.resolve(), output.resolve()
    assert original.parent == recovery.parent and original != recovery
    assert not output.is_relative_to(original) and not output.is_relative_to(recovery)
    config = json.loads((original / 'run-config.json').read_text())
    recovered_config = json.loads((recovery / 'run-config.json').read_text())
    protocol = json.loads((original / 'recovery-protocol.json').read_text())
    launch = json.loads((recovery / 'recovery-launch.json').read_text())
    ids, repeated = config['ids'], protocol['recovery_ids']
    assert ids == [i for i in range(1,66) if i != 62]
    assert recovered_config['ids'] == repeated and len(repeated) == len(set(repeated))
    for field in ['model','workers','source_commit','docker_image','timeout_seconds','data_root','scoring','mode','runner_sha256','input_hashes']:
        assert config[field] == recovered_config[field], f'Protocol mismatch: {field}'
    assert protocol['original_config_sha256'] == digest(original / 'run-config.json')
    assert launch['original_run'] == str(original) and launch['recovery_ids'] == repeated
    assert launch['original_config_sha256'] == digest(original / 'run-config.json')
    assert launch['protocol_sha256'] == digest(original / 'recovery-protocol.json')
    assert launch['audited_selection_sha256'] == digest(original / 'environment-timing-audit.v2.json')
    audits = {original: checked_audit(original, ids), recovery: checked_audit(recovery, repeated)}
    assert sorted(repeated) == sorted(sid for sid, item in audits[original].items() if item['environment_affected'])
    assert not any(x['environment_affected'] for x in audits[recovery].values()), 'Recovery was interrupted; review new environment evidence'
    source_rows = {}
    for root in [original, recovery]:
        summarize(root)  # Validates score ownership against the actual source run ID.
        source_rows[root] = pd.read_csv(root / 'summary.csv').set_index('scenario_id')
    records, provenance = [], []
    for sid in ids:
        candidates = []
        for root in [original, recovery]:
            if sid not in audits[root]:
                continue
            a = audits[root][sid]
            if root == recovery:
                assert datetime.fromisoformat(protocol['declared_utc']) < datetime.fromisoformat(a['started_utc'])
            candidates.append({'root':root, 'started_utc':a['started_utc'], 'finished':a['attempt_finished'],
                               'environment_affected':a['environment_affected']})
        choice = first_clean(candidates)
        root = choice['root']
        row = source_rows[root].loc[sid].to_dict()
        row.update(scenario_id=sid, source_run=root.name)
        records.append(row)
        result = root / f'scenario_{sid}/result.json'
        evidence = [result, *sorted((result.parent / 'trajectories').glob('*.json'))]
        grading = result.parent / 'reports/_aggregate.json'
        if grading.exists():
            evidence.append(grading)
        provenance.append({'scenario_id':sid, 'source_root':str(root), 'started_utc':choice['started_utc'],
                           'result_sha256':digest(result), 'evidence_sha256':{str(p):digest(p) for p in evidence},
                           'excluded_environment_attempts':[
                               str(x['root']) for x in candidates if x['environment_affected']]})
    rows = pd.DataFrame(records)
    state = {'planned':len(ids), 'status_counts':dict(Counter(rows.status)), 'attempt_records':len(rows),
             'source_attempt_records':len(ids)+len(repeated), 'recovery_attempt_records':len(repeated),
             'excluded_environment_attempts':len(repeated),
             'scored':int(rows.evaluator_passed.notna().sum()),
             'evaluator_passed':int(rows.evaluator_passed.eq(True).sum()),
             'strict_text_scored':int(rows.strict_text_exact_match.notna().sum()),
             'strict_text_passed':int(rows.strict_text_exact_match.eq(True).sum()),
             'selection_rule':protocol['selection_rule']}
    output.mkdir(parents=True, exist_ok=True)
    rows.to_csv(output / 'selected-summary.csv', index=False)
    (output / 'selected-summary.json').write_text(json.dumps(state, indent=2))
    manifest = {'summary':state, 'selection':provenance,
                'analysis_code_sha256':{name:digest(Path(__file__).with_name(name)) for name in
                                       ['build_selected_baseline.py','summarize_api_baseline.py','audit_environment_timing.py']},
                'source_files':{str(path):digest(path)
                for path in [original/'run-config.json', recovery/'run-config.json', original/'recovery-protocol.json',
                             recovery/'recovery-launch.json', original/'environment-timing-audit.v2.json',
                             recovery/'environment-timing-audit.v2.json']}}
    (output / 'selection.json').write_text(json.dumps(manifest, indent=2))
    return state, rows, config
