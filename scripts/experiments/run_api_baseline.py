"""One-attempt, resumable baseline. Private inputs/outputs stay outside source repos."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
from datetime import datetime, timezone

import requests
from dotenv import dotenv_values

IDS = [i for i in range(1, 66) if i != 62]


def save(path: Path, value: object) -> None:
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def call(cmd: list[str], *, env: dict, cwd: Path, log: Path, timeout: int) -> int:
    with log.open('w') as out:
        proc = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=out,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            return 124


def operations(doc: dict) -> dict:
    turns = doc['trajectory']['turns']
    tools = [c for t in turns for c in t.get('tool_calls', [])]
    return {
        'turns': len(turns), 'tool_calls': len(tools),
        'code_calls': sum(c['name'] == 'code_exec' for c in tools),
        'tokens_in': sum(t.get('input_tokens', 0) for t in turns),
        'tokens_out': sum(t.get('output_tokens', 0) for t in turns),
        'request_duration_sum_ms': sum(t.get('duration_ms') or 0 for t in turns),
        'code_duration_sum_ms': sum(c.get('duration_ms') or 0 for c in tools if c['name'] == 'code_exec'),
        'mcp_duration_sum_ms': sum(c.get('duration_ms') or 0 for c in tools if '__' in c['name']),
        'timing_note': 'Summed recorded durations; not mutually exclusive critical-path phases.',
        'estimated_cost_usd': None,
    }


def cleanup_sandboxes(workspace: Path) -> None:
    """Stop only containers whose bind mount is inside this run's workspace."""
    listed = subprocess.check_output(['docker', 'ps', '-q'], text=True).split()
    if not listed:
        return
    containers = json.loads(subprocess.check_output(['docker', 'inspect', *listed], text=True))
    for container in containers:
        owned = any(m.get('Type') == 'bind' and
                    Path(m.get('Source', '/')).resolve().is_relative_to(workspace.resolve())
                    for m in container.get('Mounts', []))
        if owned:
            subprocess.run(['docker', 'stop', '-t', '5', container['Id']],
                           check=True, stdout=subprocess.DEVNULL)


def worker(slot: int, ids: list[int], args: argparse.Namespace) -> None:
    repo, root, output = args.repo, args.data, args.output
    env = {**os.environ, **{k: v for k, v in dotenv_values(repo / '.env').items() if v is not None}}
    env.pop('AOB_READONLY', None)
    port = args.port + slot
    name = f'hpml-api-{output.name}-worker-{slot}'
    env.update(COUCHDB_USER=env.get('COUCHDB_USERNAME', 'admin'),
               COUCHDB_PASSWORD=env.get('COUCHDB_PASSWORD', 'password'),
               COUCHDB_URL=f'http://127.0.0.1:{port}', SCENARIOS_DATA_DIR=str(root),
               WANDB_MODE='offline', OTEL_EXPORTER_OTLP_ENDPOINT='', OTEL_EXPORTER_OTLP_TRACES_ENDPOINT='')
    env['COUCHDB_USERNAME'] = env['COUCHDB_USER']
    auth = (env['COUCHDB_USER'], env['COUCHDB_PASSWORD'])
    existing = subprocess.run(['docker', 'inspect', name], capture_output=True).returncode == 0
    if existing:
        subprocess.run(['docker', 'start', name], check=True, stdout=subprocess.DEVNULL)
    else:
        subprocess.run(['docker', 'run', '-d', '--name', name, '-p', f'127.0.0.1:{port}:5984',
                        '-e', 'COUCHDB_USER', '-e', 'COUCHDB_PASSWORD', 'couchdb:3.5'],
                       env=env, check=True, stdout=subprocess.DEVNULL)
    try:
        for attempt in range(30):
            try:
                if requests.get(env['COUCHDB_URL'] + '/_up', auth=auth, timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise RuntimeError('database startup timeout')
        for db in ['_users', '_replicator', '_global_changes']:
            resp = requests.put(env['COUCHDB_URL'] + '/' + db, auth=auth, timeout=10)
            if resp.status_code not in (201, 202, 412):
                resp.raise_for_status()
        for sid in ids:
            r = output / f'scenario_{sid}'
            r.mkdir(exist_ok=True)
            if (r / 'result.json').exists():
                continue
            if (r / 'started.json').exists():
                raise RuntimeError(f'scenario {sid} has interrupted attempt; inspect before retry')
            question = (root / f'scenario_{sid}' / 'question.txt').read_text()
            meta = {'scenario_id': sid, 'started_utc': datetime.now(timezone.utc).isoformat(),
                    'question_sha256': hashlib.sha256(question.encode()).hexdigest(),
                    'model': args.model, 'code_enabled': True, 'max_turns': 30,
                    'max_tokens': 64000, 'temperature': 'provider default',
                    'attempt': 1, 'worker': slot, 'timeout_seconds': args.timeout}
            save(r / 'started.json', meta)
            result = {**meta, 'status': 'setup_error', 'answer': None, 'strict_text_exact_match': False}
            try:
                rc = call([str(repo / '.venv/bin/python'), '-m', 'couchdb.init_data', str(sid), '--reset'],
                          env=env, cwd=repo, log=r / 'load.log', timeout=120)
                if rc:
                    raise RuntimeError(f'data load exit {rc}')
                counts = {}
                for db in json.loads((root / f'scenario_{sid}/manifest.json').read_text()):
                    resp = requests.get(env['COUCHDB_URL'] + '/' + db + '/_all_docs', auth=auth, timeout=30)
                    resp.raise_for_status()
                    counts[db] = sum(not x['id'].startswith('_design/') for x in resp.json()['rows'])
                result['data_counts'] = counts
                run_env = {**env, 'AGENT_TRAJECTORY_DIR': str(r / 'trajectories')}
                cmd = [str(repo / '.venv/bin/stirrup-agent'), '--model-id', args.model,
                       '--code-enabled', '--code-backend', 'docker', '--max-turns', '30',
                       '--workspace-dir', str(r / 'workspace'), '--preserve-workspace', '--json',
                       '--scenario-id', str(sid), '--run-id', f'{output.name}-scenario-{sid}', question]
                start = time.perf_counter()
                rc = call(cmd, env=run_env, cwd=repo, log=r / 'agent.log', timeout=args.timeout)
                elapsed = time.perf_counter() - start
                cleanup_sandboxes(r / 'workspace')
                result.update(exit_code=rc, elapsed_seconds=elapsed,
                              status='timeout' if rc == 124 else 'agent_error')
                trajectories = list((r / 'trajectories').glob('*.json'))
                if rc == 0 and len(trajectories) == 1:
                    doc = json.loads(trajectories[0].read_text())
                    assert doc['question'] == question
                    gold = (root / f'scenario_{sid}/groundtruth.txt').read_text().strip()
                    result.update(status='scoring_pending', execution_status='completed', answer=doc['answer'],
                                  strict_text_exact_match=doc['answer'].strip() == gold,
                                  operations=operations(doc))
                    inputs = r / 'evaluation-inputs'
                    inputs.mkdir(exist_ok=True)
                    (inputs / f'scenario_{sid}').symlink_to(root / f'scenario_{sid}', target_is_directory=True)
                    result['evaluation_exit_code'] = call(
                        [str(repo / '.venv/bin/evaluate'), '--trajectories', str(trajectories[0]),
                         '--scenarios', str(inputs), '--reports-dir', str(r / 'reports'),
                         '--scorer-default', 'static_json'],
                        env=env, cwd=repo, log=r / 'evaluation.log', timeout=120)
                    report = r / 'reports/_aggregate.json'
                    if result['evaluation_exit_code'] == 0 and report.exists():
                        parsed = json.loads(report.read_text())
                        if len(parsed.get('results', [])) == 1:
                            result['status'] = 'completed'
                        else:
                            result['status'] = 'scoring_error'
                    else:
                        result['status'] = 'scoring_error'
            except Exception as exc:
                # Avoid leaking request URLs or environment secrets in progress output.
                result['error_type'] = type(exc).__name__
                if result['status'] == 'scoring_pending':
                    result['status'] = 'scoring_error'
            save(r / 'result.json', result)
            print(json.dumps({k: result.get(k) for k in
                             ['scenario_id', 'status', 'elapsed_seconds', 'evaluation_exit_code']}), flush=True)
    finally:
        subprocess.run(['docker', 'stop', name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main() -> None:
    p = argparse.ArgumentParser()
    for name in ['repo', 'data', 'output']:
        p.add_argument('--' + name, type=lambda x: Path(x).resolve(), required=True)
    p.add_argument('--model', default='tokenrouter/qwen/qwen3.8-max')
    p.add_argument('--workers', type=int, default=1, choices=[1, 2])
    p.add_argument('--port', type=int, default=15990)
    p.add_argument('--timeout', type=int, default=600)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for sid in IDS:
        for filename in ['question.txt', 'manifest.json', 'groundtruth.txt']:
            if not (args.data / f'scenario_{sid}' / filename).is_file():
                raise FileNotFoundError(f'missing input: scenario {sid} {filename}')
        manifest = json.loads((args.data / f'scenario_{sid}/manifest.json').read_text())
        for relative in manifest.values():
            if not isinstance(relative, str) or not any(
                (parent / relative).is_file() for parent in
                (args.data / f'scenario_{sid}', args.data, args.repo / 'src/couchdb')
            ):
                raise FileNotFoundError(f'unresolved manifest dependency: scenario {sid}')
    if subprocess.check_output(['git', '-C', str(args.repo), 'status', '--porcelain']).strip():
        raise RuntimeError('baseline source is not clean')
    config = {'model': args.model, 'workers': args.workers, 'ids': IDS,
              'source_commit': subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip(),
              'docker_image': subprocess.check_output(['docker', 'image', 'inspect', 'assetops-code', '--format', '{{.Id}}'], text=True).strip(),
              'timeout_seconds': args.timeout, 'data_root': str(args.data),
              'scoring': 'static_json and separate stripped-text exact match',
              'mode': 'original code-enabled; no prompt/tool patches; no answer-based retries'}
    config['runner_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config['input_hashes'] = {
        str(f.relative_to(args.data)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(args.data.rglob('*')) if f.is_file()
    }
    if (args.output / 'run-config.json').exists():
        if json.loads((args.output / 'run-config.json').read_text()) != config:
            raise RuntimeError('resume configuration differs')
    else:
        save(args.output / 'run-config.json', config)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(worker, i, IDS[i::args.workers], args) for i in range(args.workers)]
        for future in futures:
            future.result()
    print('ALL_SCENARIOS_ATTEMPTED', flush=True)


if __name__ == '__main__':
    main()
