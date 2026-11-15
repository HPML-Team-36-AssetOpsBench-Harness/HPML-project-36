import unittest
import json
import tempfile
from pathlib import Path
from datetime import datetime, timezone, timedelta
from build_selected_baseline import first_clean, build, digest


class SelectionTests(unittest.TestCase):
    def test_clean_timeout_is_retained_even_if_later_attempt_passes(self):
        first = {'started_utc':'2026-11-14T05:00:00+00:00','finished':True,'environment_affected':False,'status':'timeout','passed':False}
        later = {'started_utc':'2026-11-14T06:00:00+00:00','finished':True,'environment_affected':False,'status':'completed','passed':True}
        self.assertIs(first_clean([later,first]), first)

    def test_interrupted_success_is_excluded_even_if_recovery_fails(self):
        original = {'started_utc':'2026-11-14T05:00:00+00:00','finished':True,'environment_affected':True,'passed':True}
        recovery = {'started_utc':'2026-11-14T06:00:00+00:00','finished':True,'environment_affected':False,'passed':False}
        self.assertIs(first_clean([original,recovery]), recovery)

    def test_missing_clean_terminal_attempt_is_refused(self):
        with self.assertRaises(RuntimeError):
            first_clean([{'started_utc':'2026-11-14T05:00:00+00:00','finished':False,'environment_affected':False}])

    def test_full_selected_inventory_keeps_clean_failures_and_score_ownership(self):
        # All files are synthetic temporary fixtures; no model or private input.
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp).resolve(); original = parent/'original'; recovery = parent/'recovery'
            original.mkdir(); recovery.mkdir()
            ids = [i for i in range(1,66) if i != 62]; repeated = [25,27,28,29,30]
            config = dict(model='test-only',workers=1,source_commit='fixture',docker_image='fixture',
                          timeout_seconds=600,data_root='fixture',scoring='fixture',mode='fixture',
                          runner_sha256='fixture',input_hashes={})
            def write(path, value): path.write_text(json.dumps(value))
            for root, inventory in [(original,ids),(recovery,repeated)]:
                write(root/'run-config.json', dict(config,ids=inventory))
                audits=[]
                for sid in inventory:
                    folder=root/f'scenario_{sid}';folder.mkdir()
                    failed=(root==original and sid in [6,27,28,29,30]) or (root==recovery and sid==25)
                    started=(datetime(2026,11,14,5 if root==original else 6,tzinfo=timezone.utc)+timedelta(seconds=sid)).isoformat()
                    # Original25 passes, but is environment-affected; recovery25
                    # times out. Correct selection must lower the numerator.
                    result=dict(scenario_id=sid,started_utc=started,status='timeout' if failed else 'completed',
                                answer=None if failed else 'synthetic',strict_text_exact_match=not failed,
                                elapsed_seconds=600 if failed else 1,evaluation_exit_code=None if failed else 0)
                    record=folder/'result.json';write(record,result)
                    if not failed:
                        (folder/'reports').mkdir()
                        write(folder/'reports/_aggregate.json',{'results':[{'scenario_id':sid,
                            'run_id':f'{root.name}-scenario-{sid}','score':{'passed':True,'score':1}}]})
                    audits.append(dict(scenario_id=sid,started_utc=started,attempt_finished=True,
                        environment_affected=root==original and sid in repeated,
                        observed_result_mtime_utc=datetime.fromtimestamp(record.stat().st_mtime,timezone.utc).isoformat()))
                write(root/'environment-timing-audit.v2.json',dict(attempts=audits,affected_scenario_ids=repeated if root==original else []))
            protocol=dict(recovery_ids=repeated,declared_utc='2026-11-14T05:59:00+00:00',
                          original_config_sha256=digest(original/'run-config.json'),selection_rule='first uninterrupted')
            write(original/'recovery-protocol.json',protocol)
            write(recovery/'recovery-launch.json',dict(original_run=str(original),recovery_ids=repeated,
                original_config_sha256=digest(original/'run-config.json'),protocol_sha256=digest(original/'recovery-protocol.json'),
                audited_selection_sha256=digest(original/'environment-timing-audit.v2.json')))
            state, rows, _ = build(original,recovery,parent/'analysis')
            self.assertEqual(state['source_attempt_records'],69)
            self.assertEqual(state['scored'],62)
            self.assertEqual(state['evaluator_passed'],62)
            self.assertEqual(state['status_counts'],{'completed':62,'timeout':2})
            self.assertEqual(rows.set_index('scenario_id').loc[6,'source_run'],'original')
            self.assertEqual(rows.set_index('scenario_id').loc[25,'source_run'],'recovery')
            # Broader, uniformly applied power audit adds original26 and
            # first-recovery28; clean connection errors29/30 must remain.
            criterion=original/'power-state-criterion-v3.json'
            write(criterion,{'criterion':'synthetic uniform power-state exclusion'})
            for sid in [29,30]:
                path=recovery/f'scenario_{sid}/result.json';value=json.loads(path.read_text())
                value.update(status='agent_error',answer=None,strict_text_exact_match=False,evaluation_exit_code=None)
                write(path,value)
            third=parent/'power-recovery';third.mkdir();new_ids=[26,28]
            write(third/'run-config.json',dict(config,ids=new_ids))
            for sid in new_ids:
                folder=third/f'scenario_{sid}';folder.mkdir()
                write(folder/'result.json',dict(scenario_id=sid,started_utc=f'2026-11-14T07:00:{sid}+00:00',
                    status='timeout' if sid==26 else 'agent_error',answer=None,strict_text_exact_match=False,
                    evaluation_exit_code=None,elapsed_seconds=600 if sid==26 else 1))
            for root,inventory,affected in [(original,ids,[25,26,27,28,29,30]),(recovery,repeated,[28]),(third,new_ids,[])]:
                audit_rows=[]
                for sid in inventory:
                    path=root/f'scenario_{sid}/result.json';value=json.loads(path.read_text())
                    audit_rows.append(dict(scenario_id=sid,started_utc=value['started_utc'],attempt_finished=True,
                        environment_affected=sid in affected,
                        observed_result_mtime_utc=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat()))
                write(root/'environment-power-audit.v3.json',dict(audit_version=3,criterion_sha256=digest(criterion),
                    attempts=audit_rows,affected_scenario_ids=affected))
            new_protocol=dict(recovery_ids=new_ids,prior_roots=[str(original),str(recovery)],
                declared_utc='2026-11-14T06:59:00+00:00',criterion_sha256=digest(criterion),
                original_config_sha256=digest(original/'run-config.json'),
                prior_audits={str(r):digest(r/'environment-power-audit.v3.json') for r in [original,recovery]})
            write(third/'power-recovery-protocol.json',new_protocol)
            write(third/'power-recovery-launch.json',dict(recovery_ids=new_ids,prior_roots=[str(original),str(recovery)],
                protocol_sha256=digest(third/'power-recovery-protocol.json'),criterion_sha256=digest(criterion),
                original_config_sha256=digest(original/'run-config.json'),run_config_sha256=digest(third/'run-config.json')))
            from power_selected_baseline import build as build_power
            state,rows,_=build_power(original,[recovery,third],parent/'power-analysis')
            self.assertEqual(state['source_attempt_records'],71)
            self.assertEqual(state['excluded_environment_attempts'],7)
            self.assertEqual(state['evaluator_passed'],58)
            self.assertEqual(state['status_counts'],{'completed':58,'timeout':3,'agent_error':3})
            self.assertEqual(rows.set_index('scenario_id').loc[29,'source_run'],'recovery')
            self.assertEqual(rows.set_index('scenario_id').loc[26,'source_run'],'power-recovery')


if __name__ == '__main__':
    unittest.main()
