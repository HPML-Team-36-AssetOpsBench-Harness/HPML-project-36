"""Guard each environment-recovery dispatch; never retry a clean outcome."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import run_api_baseline as runner
from run_environment_recovery import preflight
from power_selected_baseline import collect, digest


def hardware_ok() -> None:
    assert '"AppleClamshellState" = No' in subprocess.check_output(['ioreg','-r','-k','AppleClamshellState','-d','4'],text=True), 'Open lid before dispatch'
    assert 'AC Power' in subprocess.check_output(['pmset','-g','batt'],text=True), 'AC power required'


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--original',type=lambda x:Path(x).resolve(),required=True)
    p.add_argument('--prior-root',type=lambda x:Path(x).resolve(),action='append',required=True)
    p.add_argument('--repo',type=lambda x:Path(x).resolve(),required=True)
    p.add_argument('--output',type=lambda x:Path(x).resolve(),required=True);p.add_argument('--port',type=int,default=15990)
    args=p.parse_args();config,_,_=preflight(args.original,args.repo)
    _,roots,_,_,_,missing,_=collect(args.original,args.prior_root)
    assert missing and args.output.parent==args.original.parent and args.output not in roots
    for sid in missing:
        folder=args.output/f'scenario_{sid}'
        assert not (folder/'started.json').exists() or (folder/'result.json').exists(), 'Review interrupted attempt before any new dispatch'
    hardware_ok();args.output.mkdir(parents=True,exist_ok=True)
    criterion=args.original/'power-state-criterion-v3.json'
    protocol_core={'recovery_ids':missing,'prior_roots':[str(r) for r in roots],
                   'prior_audits':{str(r):digest(r/'environment-power-audit.v3.json') for r in roots},
                   'criterion_sha256':digest(criterion),'original_config_sha256':digest(args.original/'run-config.json'),
                   'selection_rule':'First terminal attempt with no full Sleep, restricted DarkWake or manual suspension; clean errors/timeouts retained.',
                   'dispatch':'Hardware guard before each singleton call to the unchanged worker. Database startup is outside agent timing.'}
    protocol_path=args.output/'power-recovery-protocol.json'
    if protocol_path.exists():
        protocol=json.loads(protocol_path.read_text());assert all(protocol[k]==v for k,v in protocol_core.items())
    else:
        protocol={**protocol_core,'declared_utc':datetime.now(timezone.utc).isoformat()};runner.save(protocol_path,protocol)
    predicted={**config,'ids':missing};run_config=args.output/'run-config.json'
    if run_config.exists():assert json.loads(run_config.read_text())==predicted
    else:runner.save(run_config,predicted)
    receipt={'recovery_ids':missing,'prior_roots':[str(r) for r in roots],
             'protocol_sha256':digest(protocol_path),'criterion_sha256':digest(criterion),
             'original_config_sha256':digest(args.original/'run-config.json'),
             'run_config_sha256':digest(run_config),'wrapper_sha256':digest(Path(__file__))}
    receipt_path=args.output/'power-recovery-launch.json'
    if receipt_path.exists():assert json.loads(receipt_path.read_text())==receipt
    else:runner.save(receipt_path,receipt)
    actual_worker=runner.worker
    def guarded_worker(slot,ids,settings):
        for sid in ids:
            hardware_ok()
            actual_worker(slot,[sid],settings)
    runner.worker=guarded_worker;runner.IDS=missing
    sys.argv=[runner.__file__,'--repo',str(args.repo),'--data',config['data_root'],'--output',str(args.output),
              '--workers','1','--port',str(args.port),'--model',config['model'],'--timeout',str(config['timeout_seconds'])]
    runner.main()  # Recomputes and compares the predicted config before inference.
