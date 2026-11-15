"""Replay only predeclared environment-interrupted IDs with the frozen runner."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import run_api_baseline as runner


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def preflight(original: Path, repo: Path) -> tuple:
    config = json.loads((original / 'run-config.json').read_text())
    protocol = json.loads((original / 'recovery-protocol.json').read_text())
    audit = json.loads((original / 'environment-timing-audit.v2.json').read_text())
    ids = protocol['recovery_ids']
    assert config['ids'] == [i for i in range(1,66) if i != 62]
    assert config['workers'] == 1, 'Recovery must preserve original concurrency'
    assert all((original / f'scenario_{sid}/result.json').exists() for sid in config['ids']), 'Original batch unfinished'
    assert {x['scenario_id'] for x in audit['attempts'] if x['attempt_finished']} == set(config['ids']), 'Refresh final timing audit'
    assert ids == audit['affected_scenario_ids'] and len(ids) == len(set(ids))
    assert protocol['original_config_sha256'] == digest(original / 'run-config.json')
    assert config['runner_sha256'] == digest(Path(runner.__file__))
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'], text=True).strip() == config['source_commit']
    assert subprocess.check_output(['docker','image','inspect','assetops-code','--format','{{.Id}}'],text=True).strip() == config['docker_image']
    data = Path(config['data_root'])
    assert all(digest(data / name) == expected for name, expected in config['input_hashes'].items()), 'Input changed'
    assert '"AppleClamshellState" = No' in subprocess.check_output(['ioreg','-r','-k','AppleClamshellState','-d','4'],text=True), 'Open lid required'
    assert 'AC Power' in subprocess.check_output(['pmset','-g','batt'],text=True), 'AC power required'
    return config, protocol, ids


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--original', type=lambda x:Path(x).resolve(), required=True)
    p.add_argument('--repo', type=lambda x:Path(x).resolve(), required=True)
    p.add_argument('--output', type=lambda x:Path(x).resolve(), required=True)
    p.add_argument('--port', type=int, default=15990)
    args = p.parse_args()
    config, protocol, ids = preflight(args.original, args.repo)
    assert args.output.parent == args.original.parent and args.output != args.original, 'Use a distinct sibling recovery directory'
    receipt = {'original_run':str(args.original), 'original_config_sha256':digest(args.original/'run-config.json'),
               'protocol_sha256':digest(args.original/'recovery-protocol.json'),
               'audited_selection_sha256':digest(args.original/'environment-timing-audit.v2.json'),
               'wrapper_sha256':digest(Path(__file__)), 'recovery_ids':ids,
               'mode':'Scenario-selection-only wrapper; unchanged agent/prompt/tools/model/settings. First uninterrupted recovery is retained, including valid errors/timeouts.'}
    args.output.mkdir(parents=True, exist_ok=True)
    launch = args.output / 'recovery-launch.json'
    if launch.exists():
        assert json.loads(launch.read_text()) == receipt, 'Recovery control configuration changed'
    else:
        runner.save(launch, receipt)
    # This changes scenario dispatch only in this new process. The source file,
    # inference command, agent prompt and original process remain unchanged.
    runner.IDS = ids
    sys.argv = [runner.__file__, '--repo',str(args.repo), '--data',config['data_root'],
                '--output',str(args.output), '--workers','1', '--port',str(args.port),
                '--model',config['model'], '--timeout',str(config['timeout_seconds'])]
    runner.main()
