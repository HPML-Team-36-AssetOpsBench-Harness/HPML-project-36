"""Outcome-blind selection across immutable power-audited recovery waves."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import pandas as pd
from build_selected_baseline import digest, first_clean
from summarize_api_baseline import summarize

FIELDS=['model','workers','source_commit','docker_image','timeout_seconds','data_root','scoring','mode','runner_sha256','input_hashes']


def collect(original: Path, recoveries: list[Path]) -> tuple:
    roots=[original.resolve(),*[r.resolve() for r in recoveries]]
    assert len(roots)==len(set(roots)) and all(r.parent==roots[0].parent for r in roots)
    config=json.loads((roots[0]/'run-config.json').read_text());ids=config['ids']
    assert ids==[i for i in range(1,66) if i!=62] and config['workers']==1
    criterion=roots[0]/'power-state-criterion-v3.json';criterion_hash=digest(criterion)
    candidates={sid:[] for sid in ids};audits={};configs={};controls=[]
    for index,root in enumerate(roots):
        current=json.loads((root/'run-config.json').read_text());configs[root]=current
        assert all(current[k]==config[k] for k in FIELDS)
        inventory=current['ids'];assert len(inventory)==len(set(inventory)) and set(inventory)<=set(ids)
        if index:
            missing=[sid for sid,items in candidates.items() if not any(x['finished'] and not x['environment_affected'] for x in items)]
            if index==1 and (root/'recovery-launch.json').exists():
                protocol_path=roots[0]/'recovery-protocol.json';protocol=json.loads(protocol_path.read_text())
                launch_path=root/'recovery-launch.json';launch=json.loads(launch_path.read_text())
                assert inventory==protocol['recovery_ids']==launch['recovery_ids']
                assert protocol['original_config_sha256']==digest(roots[0]/'run-config.json')
                assert launch['original_run']==str(roots[0])
                assert launch['original_config_sha256']==digest(roots[0]/'run-config.json')
                assert launch['protocol_sha256']==digest(protocol_path)
                assert launch['audited_selection_sha256']==digest(roots[0]/'environment-timing-audit.v2.json')
                controls += [protocol_path,launch_path,roots[0]/'environment-timing-audit.v2.json']
            else:
                protocol_path=root/'power-recovery-protocol.json';protocol=json.loads(protocol_path.read_text())
                launch_path=root/'power-recovery-launch.json';launch=json.loads(launch_path.read_text())
                assert inventory==protocol['recovery_ids']==missing
                assert protocol['prior_roots']==[str(r) for r in roots[:index]]
                assert protocol['criterion_sha256']==criterion_hash
                assert protocol['original_config_sha256']==digest(roots[0]/'run-config.json')
                assert launch['protocol_sha256']==digest(protocol_path)
                assert launch['recovery_ids']==inventory
                assert launch['prior_roots']==[str(r) for r in roots[:index]]
                assert launch['criterion_sha256']==criterion_hash
                assert launch['original_config_sha256']==digest(roots[0]/'run-config.json')
                assert launch['run_config_sha256']==digest(root/'run-config.json')
                for earlier in roots[:index]:
                    assert protocol['prior_audits'][str(earlier)]==digest(earlier/'environment-power-audit.v3.json')
                controls += [protocol_path,launch_path]
        else:
            protocol=None
        audit_path=root/'environment-power-audit.v3.json';audit=json.loads(audit_path.read_text())
        battery_control=root/'battery-resume-control.json'
        if battery_control.exists():
            battery=json.loads(battery_control.read_text())
            assert battery['run_config_sha256']==digest(root/'run-config.json')
            assert set(battery['scope_ids'])<=set(inventory)
            controls.append(battery_control)
            if (root/'battery-resume-completion.json').exists():controls.append(root/'battery-resume-completion.json')
        assert audit['audit_version']==3 and audit['criterion_sha256']==criterion_hash
        assert len(audit['attempts'])==len(inventory)
        by_id={x['scenario_id']:x for x in audit['attempts']}
        assert set(by_id)==set(inventory) and len(by_id)==len(inventory)
        assert audit['affected_scenario_ids']==sorted(s for s,x in by_id.items() if x['environment_affected'])
        audits[root]=audit
        for sid,a in by_id.items():
            path=root/f'scenario_{sid}/result.json';result=json.loads(path.read_text())
            assert a['attempt_finished'] and result['scenario_id']==sid and result['started_utc']==a['started_utc']
            assert result['status'] in {'completed','timeout','agent_error','setup_error','scoring_error'}
            assert datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat()==a['observed_result_mtime_utc']
            if protocol:
                assert datetime.fromisoformat(protocol['declared_utc'])<datetime.fromisoformat(a['started_utc'])
            if battery_control.exists() and sid in battery['scope_ids']:
                assert datetime.fromisoformat(battery['declared_utc'])<datetime.fromisoformat(a['started_utc'])
            candidates[sid].append({'root':root,'started_utc':a['started_utc'],'finished':True,
                                    'environment_affected':a['environment_affected']})
    missing=[sid for sid,items in candidates.items() if not any(not x['environment_affected'] for x in items)]
    return config,roots,configs,audits,candidates,missing,controls


def build(original: Path, recoveries: list[Path], output: Path) -> tuple:
    config,roots,configs,audits,candidates,missing,controls=collect(original,recoveries)
    assert not missing, f'Uninterrupted attempts still missing: {missing}'
    output=output.resolve();assert all(not output.is_relative_to(r) for r in roots)
    source_rows={}
    for root in roots:
        summarize(root);source_rows[root]=pd.read_csv(root/'summary.csv').set_index('scenario_id')
    records=[];selection=[]
    for sid,items in candidates.items():
        choice=first_clean(items);root=choice['root'];row=source_rows[root].loc[sid].to_dict()
        row.update(scenario_id=sid,source_run=root.name);records.append(row)
        folder=root/f'scenario_{sid}';evidence=[folder/'result.json',*sorted((folder/'trajectories').glob('*.json'))]
        if (folder/'reports/_aggregate.json').exists():evidence.append(folder/'reports/_aggregate.json')
        selection.append({'scenario_id':sid,'source_root':str(root),'started_utc':choice['started_utc'],
                          'evidence_sha256':{str(p):digest(p) for p in evidence},
                          'excluded_environment_attempts':[str(x['root']) for x in items if x['environment_affected']]})
    rows=pd.DataFrame(records);total=sum(len(c['ids']) for c in configs.values())
    state={'planned':64,'attempt_records':64,'source_attempt_records':total,'recovery_attempt_records':total-64,
           'excluded_environment_attempts':sum(x['environment_affected'] for v in candidates.values() for x in v),
           'status_counts':dict(Counter(rows.status)),'scored':int(rows.evaluator_passed.notna().sum()),
           'evaluator_passed':int(rows.evaluator_passed.eq(True).sum()),
           'strict_text_scored':int(rows.strict_text_exact_match.notna().sum()),
           'strict_text_passed':int(rows.strict_text_exact_match.eq(True).sum()),
           'power_state_criterion_version':3,
           'battery_resume_cases':sorted({sid for root in roots if (root/'battery-resume-control.json').exists()
                                         for sid in json.loads((root/'battery-resume-control.json').read_text())['scope_ids']}),
           'selection_rule':'First terminal attempt without full Sleep, restricted DarkWake or manual suspension; retain clean errors/timeouts regardless of score.'}
    output.mkdir(parents=True,exist_ok=True);rows.to_csv(output/'selected-summary.csv',index=False)
    (output/'selected-summary.json').write_text(json.dumps(state,indent=2))
    paths=[roots[0]/'power-state-criterion-v3.json',*controls]
    for root in roots:paths += [root/'run-config.json',root/'environment-power-audit.v3.json']
    manifest={'summary':state,'selection':selection,'source_files':{str(p):digest(p) for p in paths},
              'analysis_code_sha256':{name:digest(Path(__file__).with_name(name)) for name in
                                      ['power_selected_baseline.py','build_selected_baseline.py','summarize_api_baseline.py','audit_power_states.py','audit_environment_timing.py','analyze_api_baseline.py','resume_api_case_on_battery.py']}}
    (output/'selection.json').write_text(json.dumps(manifest,indent=2))
    return state,rows,config
