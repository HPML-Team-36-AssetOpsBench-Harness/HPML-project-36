"""Document a high-charge battery exception for the sole unstarted case28."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import run_api_baseline as runner
from power_selected_baseline import collect, digest, FIELDS


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['original','prior','run','repo']:
        p.add_argument('--'+name,type=lambda x:Path(x).resolve(),required=True)
    p.add_argument('--port',type=int,default=15990);args=p.parse_args()
    config,roots,_,_,_,missing,_=collect(args.original,[args.prior])
    assert args.run.parent==args.original.parent and args.run not in roots
    current=json.loads((args.run/'run-config.json').read_text())
    launch=json.loads((args.run/'power-recovery-launch.json').read_text())
    protocol=json.loads((args.run/'power-recovery-protocol.json').read_text())
    assert current['ids']==missing==[26,28] and all(current[k]==config[k] for k in FIELDS)
    assert launch['run_config_sha256']==digest(args.run/'run-config.json')
    assert launch['protocol_sha256']==digest(args.run/'power-recovery-protocol.json')
    assert protocol['prior_roots']==[str(r) for r in roots]
    criterion_hash=digest(args.original/'power-state-criterion-v3.json')
    original_hash=digest(args.original/'run-config.json')
    assert protocol['criterion_sha256']==launch['criterion_sha256']==criterion_hash
    assert protocol['original_config_sha256']==launch['original_config_sha256']==original_hash
    assert launch['prior_roots']==[str(r) for r in roots]
    assert launch['recovery_ids']==protocol['recovery_ids']==current['ids']
    assert all(protocol['prior_audits'][str(r)]==digest(r/'environment-power-audit.v3.json') for r in roots)
    remaining=[sid for sid in current['ids'] if not (args.run/f'scenario_{sid}/result.json').exists()]
    assert remaining==[28] and not (args.run/'scenario_28/started.json').exists()
    assert config['runner_sha256']==digest(Path(runner.__file__))
    assert subprocess.check_output(['git','-C',str(args.repo),'rev-parse','HEAD'],text=True).strip()==config['source_commit']
    assert not subprocess.check_output(['git','-C',str(args.repo),'status','--porcelain']).strip()
    assert subprocess.check_output(['docker','image','inspect','assetops-code','--format','{{.Id}}'],text=True).strip()==config['docker_image']
    data=Path(config['data_root']);assert all(digest(data/name)==sha for name,sha in config['input_hashes'].items())
    assert '"AppleClamshellState" = No' in subprocess.check_output(['ioreg','-r','-k','AppleClamshellState','-d','4'],text=True)
    power=subprocess.check_output(['pmset','-g','batt'],text=True).strip()
    charge=int(re.search(r'(\d+)%',power)[1]);assert charge>=90, 'High-charge exception only'
    modes=subprocess.check_output(['pmset','-g','custom'],text=True)
    mode_values=re.findall(r'lowpowermode\s+(\d+)\b',modes)
    assert mode_values and all(v=='0' for v in mode_values), 'Observe disabled low-power mode before resume'
    receipt={'declared_utc':datetime.now(timezone.utc).isoformat(),'scope_ids':[28],
             'run_config_sha256':digest(args.run/'run-config.json'),'source_code_sha256':digest(Path(__file__)),
             'initial_power_state':power,'battery_charge_percent':charge,'allow_battery_power':True,
             'reason':'External AC dispatch requirement relaxed only for the last unstarted API case, on high battery with lid open and idle-sleep assertion. Host only orchestrates remote inference. Record power-source variation; do not claim identical API timing power conditions.',
             'agent_method':'Unchanged original worker/model/prompt/tools/source/inputs/budget; no retry of an existing attempt in this recovery directory. Earlier environment-interrupted attempts remain preserved.'}
    control=args.run/'battery-resume-control.json'
    with control.open('x') as stream:stream.write(json.dumps(receipt,indent=2))
    cp=subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    settings=argparse.Namespace(repo=args.repo,data=data,output=args.run,port=args.port,
                                model=config['model'],timeout=config['timeout_seconds'],workers=1)
    runner.worker(0,[28],settings)
    (args.run/'battery-resume-completion.json').write_text(json.dumps({'completed_utc':datetime.now(timezone.utc).isoformat(),
        'caffeinate_pid':cp.pid,'final_power_state':subprocess.check_output(['pmset','-g','batt'],text=True).strip()},indent=2))
