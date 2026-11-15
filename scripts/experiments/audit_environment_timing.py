"""Audit OS suspension independently of benchmark answers and scores."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess


def sleep_intervals(log: str, now: datetime) -> list:
    events = []
    for line in log.splitlines():
        match = re.match(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [+-]\d{4})\s+(Sleep|Wake|DarkWake)\s{2,}(.*)$', line)
        if not match:
            continue  # In particular, 'Wake Requests' is not a power-state event.
        at = datetime.strptime(match[1], '%Y-%m-%d %H:%M:%S %z').astimezone(timezone.utc)
        kind, message = match[2], match[3]
        if kind != 'Sleep' or 'Entering Sleep state' in message:
            events.append((at, kind, message))
    intervals, pending = [], None
    for at, kind, message in sorted(events, key=lambda event: event[0]):
        if pending:
            intervals.append((pending[0], at, pending[1]))
            pending = None
        if kind == 'Sleep':
            reason = re.search(r"due to '([^']+)'", message)
            pending = (at, reason[1] if reason else 'unknown')
    if pending:
        intervals.append((pending[0], now, pending[1]))
    return intervals


def audit(root: Path, log: str, now: datetime) -> dict:
    intervals = sleep_intervals(log, now)
    pause_path = root / 'environment-pause.json'
    pause = json.loads(pause_path.read_text()) if pause_path.exists() else {}
    manually_suspended = set(pause.get('active_scenarios', []))
    attempts = []
    for started in root.glob('scenario_*/started.json'):
        meta = json.loads(started.read_text())
        start = datetime.fromisoformat(meta['started_utc'])
        result_path = started.parent / 'result.json'
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        result_at = datetime.fromtimestamp(result_path.stat().st_mtime, timezone.utc) if result_path.exists() else None
        manual = started.parent.name in manually_suspended
        cutoff = datetime.fromisoformat(pause['paused_utc']) if manual else result_at or now
        overlap = [(max(start, a), min(cutoff, b), reason) for a, b, reason in intervals if a < cutoff and b > start]
        attempts.append({
            'scenario_id': meta['scenario_id'], 'status': result.get('status', 'in_progress'),
            'started_utc': start.isoformat(),
            'observed_result_mtime_utc': result_at.isoformat() if result_at else None,
            'sleep_audit_cutoff_utc': cutoff.isoformat(),
            'calendar_attempt_span_s': (result_at - start).total_seconds() if result_at else None,
            'recorded_agent_perf_counter_s': result.get('elapsed_seconds'),
            'os_sleep_overlap_s': sum((b - a).total_seconds() for a, b, _ in overlap),
            'os_sleep_events': len(overlap), 'sleep_reasons': sorted({why for _, _, why in overlap}),
            'manual_suspension': manual, 'environment_affected': bool(overlap) or manual,
            'attempt_finished': result_at is not None,
        })
    attempts.sort(key=lambda x: x['scenario_id'])
    lo = min(datetime.fromisoformat(x['started_utc']) for x in attempts)
    return {
        'recorded_utc': now.isoformat(),
        'criteria': 'Full Entering Sleep state intervals end at first actual Wake or DarkWake; Entering DarkWake restricted-state intervals are not counted as full sleep. Any full-sleep overlap or manual suspension flags an attempt. Manual attempt is clipped at pause onset for OS sleep. Independent of answers/scores. UTC span includes setup/cleanup/scoring. Do not subtract sleep to manufacture corrected latency.',
        'os_evidence': [{'start_utc': a.isoformat(), 'end_utc': b.isoformat(), 'reason': why} for a, b, why in intervals if b > lo],
        'attempts': attempts,
        'affected_scenario_ids': [x['scenario_id'] for x in attempts if x['environment_affected']],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = audit(args.root, subprocess.check_output(['pmset', '-g', 'log'], text=True), datetime.now(timezone.utc))
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps({'affected_ids': result['affected_scenario_ids'], 'attempts': len(result['attempts'])}))
