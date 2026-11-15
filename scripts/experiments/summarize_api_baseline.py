"""Offline summary of completed attempts; never calls a model or changes scoring."""
import argparse
import csv
import html
import json
from pathlib import Path
from collections import Counter


def summarize(root: Path) -> dict:
    config = json.loads((root / 'run-config.json').read_text())
    rows = []
    for sid in config['ids']:
        folder = root / f'scenario_{sid}'
        record = folder / 'result.json'
        result = json.loads(record.read_text()) if record.exists() else {}
        ops = result.get('operations', {})
        report = folder / 'reports/_aggregate.json'
        try:
            scored = json.loads(report.read_text()).get('results', []) if report.exists() else []
        except json.JSONDecodeError:
            scored = []  # evaluator may be writing this file while monitoring
        valid = (result.get('status') == 'completed' and result.get('evaluation_exit_code') == 0
                 and len(scored) == 1 and str(scored[0].get('scenario_id')) == str(sid))
        expected_run_id = f'{root.name}-scenario-{sid}'
        valid = valid and scored[0].get('run_id', expected_run_id) == expected_run_id
        official = scored[0]['score'] if valid else {}
        rows.append({
            'scenario_id': sid,
            'status': result.get('status', 'running' if (folder / 'started.json').exists() else 'pending'),
            'strict_text_exact_match': result.get('strict_text_exact_match') if result.get('answer') is not None else None,
            'evaluator_passed': official.get('passed'),
            'evaluator_score': official.get('score'),
            'elapsed_seconds': result.get('elapsed_seconds'),
            **{k: ops.get(k) for k in ['turns', 'tool_calls', 'code_calls', 'tokens_in', 'tokens_out',
                                      'request_duration_sum_ms', 'code_duration_sum_ms', 'mcp_duration_sum_ms']},
        })
    with (root / 'summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter(r['status'] for r in rows)
    summary = {
        'planned': len(rows), 'status_counts': dict(counts),
        'attempt_records': sum((root / f'scenario_{r["scenario_id"]}/result.json').exists() for r in rows),
        'scored': sum(r['evaluator_passed'] is not None for r in rows),
        'evaluator_passed': sum(r['evaluator_passed'] is True for r in rows),
        'strict_text_passed': sum(r['strict_text_exact_match'] is True for r in rows),
        'strict_text_scored': sum(r['strict_text_exact_match'] is not None for r in rows),
        'performance_note': 'Single attempt per scenario; timings include agent startup/API/tools/code. '
                            'Recorded duration sums can overlap and are not a critical-path decomposition.',
        'dataset_note': 'Previously explored benchmark; not untouched held-out evaluation.',
    }
    protocol_path = root / 'recovery-protocol.json'
    if protocol_path.exists():
        protocol = json.loads(protocol_path.read_text())
        summary['environment_interrupted_ids'] = protocol['recovery_ids']
        summary['report_scope'] = ('Raw original attempts, including environment interruptions. '
                                   'Use the reviewed selected summary after recovery for the final baseline.')
    (root / 'summary.json').write_text(json.dumps(summary, indent=2))
    headers = list(rows[0])
    table = '<tr>' + ''.join(f'<th>{html.escape(h)}</th>' for h in headers) + '</tr>'
    for row in rows:
        table += '<tr>' + ''.join(f'<td>{html.escape(str(row[k]))}</td>' for k in headers) + '</tr>'
    page = ('<!doctype html><meta charset="utf-8"><title>AssetOpsBench API baseline</title>'
            '<style>body{font:14px system-ui;padding:24px}table{border-collapse:collapse}'
            'td,th{padding:8px;border:1px solid #ddd}th{position:sticky;top:0;background:#eee}</style>'
            '<h1>AssetOpsBench API baseline</h1><p>Refresh after regenerating this local summary. '
            'No proprietary question, answer or record text is displayed.</p><pre>' +
            html.escape(json.dumps(summary, indent=2)) + '</pre><table>' + table + '</table>')
    (root / 'dashboard.html').write_text(page)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    print(json.dumps(summarize(p.parse_args().root), indent=2))
