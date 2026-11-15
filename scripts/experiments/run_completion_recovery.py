"""Separate longer-budget completion trial; preserve the frozen 600s baseline."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import run_api_baseline as runner


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hardware_state():
    lid = subprocess.check_output(['ioreg', '-r', '-k', 'AppleClamshellState', '-d', '4'], text=True)
    battery = subprocess.check_output(['pmset', '-g', 'batt'], text=True)
    assert '"AppleClamshellState" = No' in lid, 'Open lid required before next scenario'
    percent = re.search(r'(\d+)%;', battery)
    assert 'AC Power' in battery or (percent and int(percent[1]) >= 90), 'Connect power before next scenario'
    return {'utc': datetime.now(timezone.utc).isoformat(), 'lid_open': True, 'battery': battery.strip()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=lambda x: Path(x).resolve(), required=True)
    args = p.parse_args()
    home = Path(__file__).resolve().parent.parent
    repo = home / 'AssetOpsBench'
    original = home / 'private-data/runs/api-baseline64-20261114'
    selection_path = home / 'reports/api-baseline64-20261114/selection.json'
    config = json.loads((original / 'run-config.json').read_text())
    selection = json.loads(selection_path.read_text())['selection']
    failed = []
    for item in selection:
        sid = item['scenario_id']
        result_path = Path(item['source_root']) / f'scenario_{sid}/result.json'
        assert item['evidence_sha256'][str(result_path)] == digest(result_path)
        result = json.loads(result_path.read_text())
        if result['status'] in ('timeout', 'agent_error'):
            failed.append(sid)
    assert sorted(failed) == [6,13,29,30,31,32,39,40,41,42,47,49,56,57,59,60,65]
    ids = [29,30] + [sid for sid in failed if sid not in (29,30)]
    assert digest(Path(runner.__file__)) == config['runner_sha256']
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'], text=True).strip() == config['source_commit']
    assert subprocess.check_output(['docker','image','inspect','assetops-code','--format','{{.Id}}'], text=True).strip() == config['docker_image']
    data = Path(config['data_root'])
    assert all(digest(data / name) == value for name,value in config['input_hashes'].items())
    preserved = {Path(item['source_root']).resolve() for item in selection}
    assert args.output.parent == original.parent and args.output not in preserved
    for sid in ids:
        folder = args.output / f'scenario_{sid}'
        assert not (folder / 'started.json').exists() or (folder / 'result.json').exists(), 'Review interrupted attempt before resuming'
    args.output.mkdir(exist_ok=True)
    protocol = {'ids': ids, 'timeout_seconds': 1800, 'max_turns':30,
                'original_selection_sha256':digest(selection_path), 'wrapper_sha256':digest(Path(__file__)),
                'purpose':'Completion recovery, not replacement of original 600-second baseline.',
                'policy':'One attempt per ID; keep errors and incorrect answers; no correctness-based retries.',
                'changes':'Only scenario dispatch and outer timeout; original agent, model, prompt and tools.',
                'guard':'Lid open; AC or at least 90 percent battery. Caffeinate prevents idle sleep only.'}
    path = args.output / 'completion-protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol
    else:
        runner.save(path, protocol)
    actual_worker = runner.worker
    def guarded_worker(slot, scenario_ids, settings):
        for sid in scenario_ids:
            folder = args.output / f'scenario_{sid}'
            if (folder / 'result.json').exists():
                continue
            state = hardware_state()
            folder.mkdir(exist_ok=True)
            runner.save(folder / 'dispatch-power.json', state)
            actual_worker(slot, [sid], settings)
    runner.worker = guarded_worker
    runner.IDS = ids
    sys.argv = [runner.__file__, '--repo',str(repo),'--data',str(data),'--output',str(args.output),
                '--workers','1','--port','15990','--model',config['model'],'--timeout','1800']
    runner.main()


if __name__ == '__main__':
    main()
