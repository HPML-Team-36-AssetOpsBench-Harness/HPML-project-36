"""Version3: distinguish full sleep and restricted DarkWake uniformly."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
from audit_environment_timing import audit


def power_intervals(log: str, now: datetime) -> list:
    events = []
    for line in log.splitlines():
        m = re.match(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [+-]\d{4})\s+(Sleep|Wake|DarkWake)\s{2,}(.*)$', line)
        if m and (m[2] != 'Sleep' or re.search(r'Entering (?:Sleep|DarkWake) state', m[3])):
            events.append((datetime.strptime(m[1],'%Y-%m-%d %H:%M:%S %z').astimezone(timezone.utc),m[2],m[3]))
    segments, pending = [], None
    for at, kind, message in sorted(events, key=lambda x:x[0]):
        if pending:
            segments.append((pending[0],at,pending[1]))
        if kind == 'Wake':
            pending = None
        else:
            state = 'full_sleep' if kind == 'Sleep' and 'Entering Sleep state' in message else 'restricted_darkwake'
            pending = (at,state)
    if pending:
        segments.append((pending[0],now,pending[1]))
    return segments


def power_audit(root: Path, log: str, now: datetime, criterion: Path) -> dict:
    result = audit(root,log,now)  # Reuse only attempt boundaries/manual-pause metadata.
    intervals = power_intervals(log,now)
    for item in result['attempts']:
        start = datetime.fromisoformat(item['started_utc'])
        end = datetime.fromisoformat(item['sleep_audit_cutoff_utc'])
        overlaps = [(max(start,a),min(end,b),state) for a,b,state in intervals if a<end and b>start]
        item['full_sleep_overlap_s'] = sum((b-a).total_seconds() for a,b,s in overlaps if s=='full_sleep')
        item['restricted_darkwake_overlap_s'] = sum((b-a).total_seconds() for a,b,s in overlaps if s=='restricted_darkwake')
        item['environment_affected'] = bool(overlaps) or item['manual_suspension']
        for old in ['os_sleep_overlap_s','os_sleep_events','sleep_reasons']:
            item.pop(old,None)
    result['audit_version'] = 3
    result['criterion_sha256'] = hashlib.sha256(criterion.read_bytes()).hexdigest()
    result['criteria'] = json.loads(criterion.read_text())['criterion']
    result['affected_scenario_ids'] = [x['scenario_id'] for x in result['attempts'] if x['environment_affected']]
    lo = min(datetime.fromisoformat(x['started_utc']) for x in result['attempts'])
    result['power_evidence'] = [{'start_utc':a.isoformat(),'end_utc':b.isoformat(),'state':s} for a,b,s in intervals if b>lo]
    result.pop('os_evidence',None)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--criterion',type=Path,required=True);args=p.parse_args()
    if args.output.name != 'environment-power-audit.v3.json':
        raise ValueError('Use the separate version3 audit filename; preserve earlier audits')
    value=power_audit(args.root,subprocess.check_output(['pmset','-g','log'],text=True),datetime.now(timezone.utc),args.criterion)
    with args.output.open('x') as stream:
        stream.write(json.dumps(value,indent=2))
    print(json.dumps({'version':3,'attempts':len(value['attempts']),'affected_ids':value['affected_scenario_ids']}))
