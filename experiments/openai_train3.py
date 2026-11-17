"""Bounded direct-OpenAI Stirrup seed pilot: train 1, 10, 31 only.

The key arrives on stdin, stays in memory and is sent to children on stdin.
Raw trajectories/logs stay in the private output directory.
"""
import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
import time

MODEL = 'gpt-5-nano-2025-08-07'
IDS = (1, 10, 31)
MAX_ATTEMPTS = 96
# Conservative per-request reservation at public standard pricing:
# even a full 400k input + 128k output costs <= $0.0712.
WORST_REQUEST_USD = 0.0712


def reported_cost(input_tokens, output_tokens):
    return (input_tokens * 0.05 + output_tokens * 0.40) / 1_000_000


def save(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def reserve_attempt(path, limit=MAX_ATTEMPTS):
    used = len(path.read_text().splitlines()) if path.exists() else 0
    if used >= limit:
        raise RuntimeError('Pilot request ceiling reached')
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps({'attempt': used + 1, 'model': MODEL,
                                 'utc': datetime.now(timezone.utc).isoformat()}) + '\n')
    return used + 1


def cleanup_workspaces(workspace):
    ids = subprocess.check_output(['docker','ps','-q'], text=True).split()
    if not ids:
        return
    for item in json.loads(subprocess.check_output(['docker','inspect',*ids], text=True)):
        if any(m.get('Type') == 'bind' and Path(m.get('Source','/')).resolve().is_relative_to(workspace.resolve())
               for m in item.get('Mounts',[])):
            subprocess.run(['docker','stop','-t','3',item['Id']], check=True, stdout=subprocess.DEVNULL)


async def child(args, api_key):
    from optimize.stirrup_prompt import injected_runner_class
    from stirrup.clients.chat_completions_client import ChatCompletionsClient
    from observability import set_run_context
    Runner = injected_runner_class()
    folder = args.output / f'scenario_{args.child}'
    folder.mkdir(exist_ok=True)
    workspace = folder / 'workspace'
    workspace.mkdir(exist_ok=True)
    usage_path = args.output / 'usage.jsonl'

    class PilotRunner(Runner):
        def _build_client(self):
            client = ChatCompletionsClient(model=MODEL, max_tokens=64000,
                context_window_tokens=100000, api_key=api_key,
                base_url='https://api.openai.com/v1', max_retries=0, timeout=600)
            original = client._client.chat.completions.create
            async def metered_create(**kwargs):
                reserve_attempt(args.output / 'attempts.jsonl')
                start = time.perf_counter()
                try:
                    response = await original(**kwargs)
                except Exception as exc:
                    with usage_path.open('a') as f:
                        f.write(json.dumps({'scenario_id':args.child,'status':'error',
                                            'error_type':type(exc).__name__,
                                            'seconds':time.perf_counter()-start})+'\n')
                    raise
                usage = response.usage
                with usage_path.open('a') as f:
                    f.write(json.dumps({'scenario_id':args.child,'status':'returned',
                        'seconds':time.perf_counter()-start,
                        'input_tokens':usage.prompt_tokens if usage else None,
                        'output_tokens':usage.completion_tokens if usage else None})+'\n')
                return response
            client._client.chat.completions.create = metered_create
            return client

    runner = PilotRunner(instruction=Runner.seed_instruction(), model='openai/'+MODEL,
        code_enabled=True, code_backend='docker', max_turns=30,
        workspace_dir=workspace, preserve_workspace=True)
    prompt = runner._build_system_prompt()  # validates source/config/hash before any call
    question = (args.data / f'scenario_{args.child}' / 'question.txt').read_text(encoding='utf-8')
    start = time.perf_counter()
    outcome = {'scenario_id':args.child,'status':'agent_error',
               'prompt_sha256':hashlib.sha256(prompt.encode()).hexdigest()}
    try:
        set_run_context(run_id=f'pilot-scenario-{args.child}', scenario_id=str(args.child))
        result = await runner.run(question)
        save(folder/'prediction.private.json',asdict(result))
        outcome.update(status='completed' if result.answer.strip() else 'no_answer',
                       model_calls=len(result.trajectory.turns),
                       tool_calls=len(result.trajectory.all_tool_calls),
                       input_tokens=result.trajectory.total_input_tokens,
                       output_tokens=result.trajectory.total_output_tokens)
    except Exception as exc:
        outcome['error_type'] = type(exc).__name__
    outcome['elapsed_seconds'] = time.perf_counter()-start
    save(folder/'result.json',outcome)


def controller(args, api_key):
    from dotenv import dotenv_values
    import requests
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if any(args.output.iterdir()) and not args.resume:
        raise ValueError('Use a fresh output directory')
    if args.resume:
        config = json.loads((args.output/'configuration.json').read_text())
        if config['model'] != MODEL or config['ids'] != list(IDS):
            raise ValueError('Resume configuration mismatch')
        for sid in IDS:
            result_path = args.output/f'scenario_{sid}'/'result.json'
            if result_path.exists():
                result = json.loads(result_path.read_text())
                if result.get('scenario_id') != sid or result.get('status') != 'completed' or 'official_passed' not in result:
                    raise ValueError('Resume requires a completed, scored existing result')
    env = {**os.environ, **{k:v for k,v in dotenv_values(args.repo/'.env').items() if v is not None}}
    env.pop('PYTHONPATH',None)
    env.pop('AOB_READONLY',None)
    # No model secrets are passed through the environment or command line.
    for name in ['OPENAI_API_KEY','TOKENROUTER_API_KEY','ANTHROPIC_API_KEY','LITELLM_API_KEY']:
        env[name] = ''
    env.update(COUCHDB_USER='hpmlpilot',COUCHDB_USERNAME='hpmlpilot',COUCHDB_PASSWORD=secrets.token_hex(16),
        COUCHDB_URL='http://127.0.0.1:15993',SCENARIOS_DATA_DIR=str(args.data),
        WANDB_MODE='offline',OTEL_SDK_DISABLED='true',OTEL_EXPORTER_OTLP_ENDPOINT='',
        OTEL_EXPORTER_OTLP_TRACES_ENDPOINT='')
    auth=(env['COUCHDB_USER'],env['COUCHDB_PASSWORD'])
    name='hpml-openai-train3-'+datetime.now().strftime('%Y%m%d%H%M%S')
    save(args.output/('resume-configuration.json' if args.resume else 'configuration.json'),{'model':MODEL,'ids':list(IDS),'split':'train',
        'prompt':'unchanged seed','deadline_seconds':600,'max_turns':30,'max_output_tokens':64000,
        'temperature':'provider default','context_window_tokens':100000,
        'sdk_retries':0,'max_attempts':MAX_ATTEMPTS,'user_budget_usd':20,
        'worst_request_reservation_usd':WORST_REQUEST_USD,
        'worst_total_reservation_usd':MAX_ATTEMPTS*WORST_REQUEST_USD,
        'pricing_input_per_million':0.05,'pricing_output_per_million':0.40,
        'limitations':'one pass, direct OpenAI client with retries disabled; not a GEPA result',
        'source_hash':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    subprocess.run(['docker','run','-d','--name',name,'-p','127.0.0.1:15993:5984',
                    '-e','COUCHDB_USER','-e','COUCHDB_PASSWORD','couchdb:3.5'],env=env,check=True,stdout=subprocess.DEVNULL)
    try:
        for _ in range(30):
            try:
                if requests.get(env['COUCHDB_URL']+'/_up',auth=auth,timeout=2).ok: break
            except requests.RequestException: pass
            time.sleep(1)
        else: raise RuntimeError('Database not ready')
        for db in ['_users','_replicator','_global_changes']:
            requests.put(env['COUCHDB_URL']+'/'+db,auth=auth,timeout=10).raise_for_status()
        for sid in IDS:
            result_path = args.output/f'scenario_{sid}'/'result.json'
            if args.resume and result_path.exists():
                print(json.dumps(json.loads(result_path.read_text())),flush=True)
                continue
            folder=args.output/f'scenario_{sid}'; folder.mkdir()
            with (folder/'load.private.log').open('w') as log:
                subprocess.run([str(args.repo/'.venv/bin/python'),'-m','couchdb.init_data',str(sid),'--reset'],
                               cwd=args.repo,env=env,stdout=log,stderr=log,timeout=120,check=True)
            run_env={**env,'AGENT_TRAJECTORY_DIR':str(folder/'trajectories')}
            with (folder/'agent.private.log').open('w') as log:
                proc=subprocess.Popen([str(args.repo/'.venv/bin/python'),str(Path(__file__).resolve()),
                    '--repo',str(args.repo),'--data',str(args.data),'--output',str(args.output),'--child',str(sid)],
                    cwd=args.repo,env=run_env,stdin=subprocess.PIPE,stdout=log,stderr=log,start_new_session=True,text=True)
                try:
                    proc.communicate(json.dumps({'api_key':api_key}),timeout=600)
                except subprocess.TimeoutExpired:
                    import signal
                    os.killpg(proc.pid,signal.SIGTERM); proc.wait(timeout=15)
                    save(folder/'result.json',{'scenario_id':sid,'status':'timeout','elapsed_seconds':600})
            cleanup_workspaces(folder/'workspace')
            result_path=folder/'result.json'
            if not result_path.exists():
                raise RuntimeError(f'Pilot child failed before result for {sid}; inspect private log')
            row=json.loads(result_path.read_text())
            if row['status']=='completed':
                inputs=folder/'evaluation-inputs'; inputs.mkdir()
                (inputs/f'scenario_{sid}').symlink_to(args.data/f'scenario_{sid}',target_is_directory=True)
                trajectories=list((folder/'trajectories').glob('*.json'))
                if len(trajectories)!=1: raise RuntimeError('Expected one trajectory')
                with (folder/'evaluation.private.log').open('w') as log:
                    subprocess.run([str(args.repo/'.venv/bin/evaluate'),'--trajectories',str(trajectories[0]),
                        '--scenarios',str(inputs),'--reports-dir',str(folder/'reports'),'--scorer-default','static_json'],
                        cwd=args.repo,env=env,stdout=log,stderr=log,timeout=120,check=True)
                scored=json.loads((folder/'reports/_aggregate.json').read_text())['results'][0]['score']
                if scored.get('details',{}).get('error') in ['invalid_scenario_meta','invalid_ground_truth']:
                    raise RuntimeError('Invalid scoring configuration')
                row.update(official_passed=scored['passed'],official_score=scored['score'],scorer=scored['scorer'])
                save(result_path,row)
            print(json.dumps(row),flush=True)
    finally:
        subprocess.run(['docker','stop','-t','3',name],stdout=subprocess.DEVNULL)
    rows=[json.loads((args.output/f'scenario_{sid}/result.json').read_text()) for sid in IDS]
    usage=[json.loads(s) for s in (args.output/'usage.jsonl').read_text().splitlines()] if (args.output/'usage.jsonl').exists() else []
    inp=sum(r.get('input_tokens') or 0 for r in usage); out=sum(r.get('output_tokens') or 0 for r in usage)
    summary={'n':len(rows),'completed':sum(r['status']=='completed' for r in rows),
             'passed':sum(bool(r.get('official_passed')) for r in rows),
             'reported_input_tokens':inp,'reported_output_tokens':out,
             'reported_cost_usd':reported_cost(inp,out),
             'attempts':len((args.output/'attempts.jsonl').read_text().splitlines()) if (args.output/'attempts.jsonl').exists() else 0,
             'attempts_without_usage':sum(r['status']!='returned' or r.get('input_tokens') is None for r in usage)}
    save(args.output/'summary.json',summary); print(json.dumps(summary),flush=True)


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('--repo',type=Path,required=True); parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); parser.add_argument('--child',type=int,choices=IDS)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    secret=json.load(sys.stdin)['api_key']
    if args.child is not None: asyncio.run(child(args,secret))
    else: controller(args,secret)
