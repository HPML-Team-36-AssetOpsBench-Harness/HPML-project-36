"""One real GEPA proposal, six allowlisted scenarios, shared $2/$20 budget.

Credentials arrive on stdin only. Run this controller in the team environment;
rollouts execute in the pinned AssetOpsBench environment in fresh processes.
"""
import argparse
import asyncio
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import asdict
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments.openai_train3 import cleanup_workspaces, save
from experiments.shared_budget import (Budget, BudgetExceeded, MODEL, RESERVATION,
                                      metered_call, token_cost, ledger_upper_bound, experiment_lock, amount)
from experiments.api_config import APIConfig

TRAIN = ('1', '10', '31')
VAL = ('5', '6', '12')
EDIT_KINDS = frozenset({'script_format', 'bounded_repair', 'finish'})
REFLECTION_SYSTEM_PROMPT = (
    'Improve the current general instruction using sanitized training feedback. '
    'Do not rewrite, delete or replace the current instruction. Return JSON with exactly one key: edits, '
    'a list of one to three objects with exactly two keys: kind and text. '
    'Use each kind at most once: script_format, bounded_repair, finish. '
    'Each text must be one short instruction on a single line, at most 240 characters. '
    'Only add task-independent operational constraints addressing these three concerns: '
    'script_format: code_exec accepts shell commands; after JSON decoding script line breaks must be actual newlines, '
    'not literal backslash-n characters, and a here-doc closing delimiter must be alone on its line. '
    'bounded_repair: after two consecutive command-format or syntax failures, change approach rather than '
    'regenerating the same broken command pattern. '
    'finish: reserve the final two turns for completing the requested result and calling finish; never fabricate a value. '
    'Do not add report templates, confidence fields, recommendations, clarification requests, '
    'questions to the user, code examples, demonstrations, or extra output requirements. '
    'Do not include scenario IDs, guessed answers, reference values or the training feedback itself. '
    'The existing task, output-format, tool and finish contracts must remain unchanged.'
)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def terminate_child(proc) -> None:
    """Do not leave a paid worker running when its controller is interrupted."""
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def exception_leaves(exc: BaseException) -> list[BaseException]:
    if isinstance(exc, BaseExceptionGroup):
        return [leaf for child in exc.exceptions for leaf in exception_leaves(child)]
    return [exc]


def reflection_records(dataset: dict) -> list[dict]:
    """Revalidate the narrow export boundary before invoking the paid reflector."""
    from optimize.bound_rollout import ERROR_CATEGORIES
    if set(dataset) != {'instruction'} or not dataset['instruction']:
        raise ValueError('Invalid reflection dataset')
    result = []
    for row in dataset['instruction']:
        if set(row) != {'scenario_id', 'score', 'feedback', 'tool_counts', 'error_categories'}:
            raise ValueError('Unexpected reflection fields')
        if row['scenario_id'] not in TRAIN or type(row['score']) not in (int, float) or row['score'] not in (0, 1):
            raise ValueError('Only approved training feedback is allowed')
        allowed = {'The answer passed.'} if row['score'] == 1 else {
            'The answer did not pass.', 'The execution did not complete.'}
        if row['feedback'] not in allowed:
            raise ValueError('Inconsistent reflection outcome')
        counts = row['tool_counts']
        if set(counts) != {'mcp', 'code', 'other'} or any(type(v) is not int or v < 0 for v in counts.values()):
            raise ValueError('Invalid tool counts')
        tags = row['error_categories']
        if not isinstance(tags, (list, tuple)) or any(type(t) is not str or t not in ERROR_CATEGORIES for t in tags):
            raise ValueError('Invalid error categories')
        result.append({'scenario_id': row['scenario_id'], 'score': float(row['score']),
                       'feedback': row['feedback'], 'tool_counts': dict(counts),
                       'error_categories': list(tags)})
    return result


def reflection_messages(instruction: str, records: list[dict]) -> list[dict]:
    safe = reflection_records({'instruction': records})
    return [{'role':'system','content':REFLECTION_SYSTEM_PROMPT},
            {'role':'user','content':json.dumps({'current_instruction':instruction,'training_feedback':safe})}]


def apply_reflection_edits(instruction: str, proposed: dict) -> str:
    """Append up to three short operations; the seed remains a literal prefix.

    Count, shape and size are enforced here. Semantic compliance with the
    reflector's prohibitions still requires candidate review, not a text filter.
    """
    if not isinstance(proposed, dict) or set(proposed) != {'edits'}:
        raise ValueError('Invalid reflection response')
    edits = proposed['edits']
    if not isinstance(edits, list) or not 1 <= len(edits) <= 3:
        raise ValueError('Expected one to three short edits')
    seen = set()
    additions = []
    for edit in edits:
        if not isinstance(edit, dict) or set(edit) != {'kind','text'}:
            raise ValueError('Invalid short edit')
        kind, text = edit['kind'], edit['text']
        if type(kind) is not str or kind not in EDIT_KINDS or kind in seen:
            raise ValueError('Invalid or duplicate edit kind')
        if (not isinstance(text, str) or not text.strip() or len(text) > 240
                or len(text.splitlines()) != 1 or '```' in text):
            raise ValueError('Edit must be short, single-line text without code fences')
        seen.add(kind)
        additions.append(text.strip())
    return instruction + '\n\n' + '\n'.join(additions)


class OneProposal:
    def __init__(self, reflect):
        self.reflect = reflect
        self.used = False
        self.candidate = None

    def __call__(self, candidate, dataset, components):
        if self.used or components != ['instruction']:
            raise ValueError('Only one instruction proposal is permitted')
        safe = reflection_records(dataset)
        self.used = True  # set before the request; failures cannot trigger a retry
        instruction = self.reflect(candidate['instruction'], safe)
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction) > 20000:
            raise ValueError('Invalid proposed instruction')
        self.candidate = {'instruction': instruction}
        return dict(self.candidate)


def optimize_once(seed: str, rollout, proposer: OneProposal):
    import gepa
    from optimize.stirrup_gepa import StirrupGEPAAdapter
    adapter = StirrupGEPAAdapter(rollout)
    result = gepa.optimize(
        seed_candidate={'instruction': seed}, trainset=[{'scenario_id': s} for s in TRAIN],
        valset=[{'scenario_id': s} for s in VAL], adapter=adapter,
        custom_candidate_proposer=proposer, reflection_minibatch_size=3,
        max_metric_calls=12, stop_callbacks=lambda state: proposer.used,
        use_merge=False, seed=0, skip_perfect_score=False, display_progress_bar=False,
        raise_on_exception=True,
    )
    # GEPA may reject on train before running validation. Evaluate the one
    # frozen proposal regardless; the rollout cache avoids duplicate calls.
    if proposer.candidate is not None:
        adapter.evaluate([{'scenario_id': s} for s in VAL], proposer.candidate)
    return result


def baseline_description() -> dict:
    from optimize.stirrup_prompt import injected_runner_class, BASELINE_COMMIT
    Runner = injected_runner_class()
    runner = Runner(instruction=Runner.seed_instruction(), code_enabled=True, code_backend='docker', max_turns=30)
    prompt = runner._build_system_prompt()
    return {'instruction': Runner.seed_instruction(), 'baseline_commit': BASELINE_COMMIT,
            'seed_prompt_sha256': digest(prompt)}


async def request_reflection(api_key: str, budget: Budget, instruction: str,
                             records: list[dict], *, client_factory=None):
    messages = reflection_messages(instruction, records)
    if client_factory is None:
        import openai
        client_factory = openai.AsyncOpenAI
    config = budget.api_config
    async with client_factory(api_key=api_key, **config.client_options()) as client:
        return await metered_call(client.chat.completions.create, budget, 'reflection',
            model=config.model, max_completion_tokens=16384,
            response_format={'type':'json_object'}, messages=messages)


def child_rollout(args, payload):
    import openai
    from optimize.bound_rollout import run_bound, RolloutExecutionError
    from evaluation.scenario import load_scenario
    from evaluation.aob_scorer import official_scores
    from optimize.stirrup_prompt import injected_runner_class
    from stirrup.clients.chat_completions_client import ChatCompletionsClient
    from observability import set_run_context
    from stirrup.core.exceptions import ContextOverflowError, OutputTokenLimitError, IncompleteResponseError
    if args.sid not in TRAIN + VAL:
        raise ValueError('Unapproved scenario ID')
    folder = args.output/'rollouts'/args.run_id
    instruction = payload['instruction']
    budget = Budget(args.output/'budget.json')
    config = budget.api_config
    Runner = injected_runner_class()

    class MeteredRunner(Runner):
        def _build_client(self):
            client = ChatCompletionsClient(model=config.model, max_tokens=64000,
                context_window_tokens=100000, api_key=payload['api_key'],
                **config.client_options())
            create = client._client.chat.completions.create
            async def call(**kwargs):
                return await metered_call(create, budget, 'rollout', **kwargs)
            client._client.chat.completions.create = call
            return client

    runner = MeteredRunner(instruction=instruction, model=config.provider+'/'+config.model,
        code_enabled=True, code_backend='docker', max_turns=30,
        workspace_dir=folder/'workspace', preserve_workspace=True)
    prompt = runner._build_system_prompt()
    observed = {}
    def execute(question, supplied_instruction):
        if supplied_instruction != instruction:
            raise ValueError('Instruction mismatch')
        set_run_context(run_id=args.run_id, scenario_id=args.sid)
        try:
            result = asyncio.run(runner.run(question))
        except Exception as exc:
            leaves = exception_leaves(exc)
            if any(isinstance(leaf, BudgetExceeded) for leaf in leaves):
                raise BudgetExceeded('API budget boundary reached') from None
            if all(isinstance(leaf, (openai.APIConnectionError, openai.APITimeoutError,
                                     openai.InternalServerError, TimeoutError, ContextOverflowError,
                                     OutputTokenLimitError, IncompleteResponseError)) for leaf in leaves):
                raise RolloutExecutionError('Agent execution failed') from None
            raise
        save(folder/'prediction.private.json', asdict(result))
        observed.update(model_calls=len(result.trajectory.turns),
                        tool_calls=len(result.trajectory.all_tool_calls))
        return result

    def score(sid, answer):
        reference = load_scenario(sid, with_answer=True).ground_truth
        scored = official_scores([(reference, answer)], scenario_ids=[sid])[0]
        save(folder/'score.private.json', scored)
        observed.update(official_passed=scored['official_passed'],
                        official_score=scored['official_score'], scorer=scored['official_scorer'])
        return scored

    started = time.perf_counter()
    bound = run_bound(args.sid, instruction, execute, score)
    row = {'run_id': args.run_id, 'scenario_id': args.sid, 'instruction_sha256': digest(instruction),
           'prompt_sha256': digest(prompt), 'status': bound.status,
           'elapsed_seconds': time.perf_counter()-started, 'strict_pass': bound.score,
           'error_categories': list(bound.error_categories), **observed}
    save(folder/'result.json', {'summary': row, 'bound': asdict(bound)})


def previous_upper_bound(parent: Path, *, exclude_round: Path | None = None) -> Decimal:
    """Count pilots once plus each distinct terminal GEPA round's own requests."""
    total = Decimal('0')
    for name in ('openai-train3-2026-11-16T21-01-44-539Z', 'openai-train3-2026-11-16T21-05-19-303Z'):
        folder = parent/name
        attempts = len((folder/'attempts.jsonl').read_text().splitlines())
        usage = [json.loads(line) for line in (folder/'usage.jsonl').read_text().splitlines()]
        known = [r for r in usage if r['status'] == 'returned' and r.get('input_tokens') is not None and r.get('output_tokens') is not None]
        if len(usage) > attempts:
            raise ValueError('Invalid previous usage records')
        total += sum((token_cost(r['input_tokens'],r['output_tokens']) for r in known),Decimal('0'))
        total += (attempts-len(known))*RESERVATION
    def identity(data):
        rid=data.get('round_id')
        if rid is not None:
            if type(rid) is not str or not rid:
                raise ValueError('Invalid round identity')
            return 'id:'+rid
        # Old ledgers lack IDs. Their immutable request history includes request
        # timestamps; identical backups must not become additional paid rounds.
        return 'legacy:'+digest(json.dumps(data['requests'],sort_keys=True))
    excluded = None
    excluded_own = Decimal('0')
    declared_floor = total
    if exclude_round is not None:
        excluded = json.loads((exclude_round/'budget.json').read_text())
        excluded_own = ledger_upper_bound(excluded)
        declared_floor = max(declared_floor,amount(excluded['prior_upper_usd'])+excluded_own)
    seen = {}
    for folder in sorted(parent.glob('gepa-one-round-*')):
        if not folder.is_dir():
            raise ValueError('Invalid historical run directory')
        data=json.loads((folder/'budget.json').read_text())
        own=ledger_upper_bound(data)
        key=identity(data)
        signature=digest(json.dumps(data,sort_keys=True))
        if excluded is not None and key==identity(excluded):
            if data!=excluded:
                raise ValueError('Conflicting copies of a round ledger')
            continue
        summary=json.loads((folder/'summary.json').read_text())
        status=summary.get('status')
        if status not in {'completed','no_candidate','budget_exceeded','interrupted'} and not (
                isinstance(status,str) and status.startswith('stopped_')):
            raise ValueError('Historical run is not terminal')
        if key in seen:
            if seen[key]!=signature:
                raise ValueError('Conflicting copies of a round ledger')
            continue
        seen[key]=signature
        total+=own
        declared_floor=max(declared_floor,amount(data['prior_upper_usd'])+own)
    # Prior headers and the last observed family total are guards, not another
    # fee to add. Missing/moved history must not silently reduce the budget.
    floor_path=parent/'.gepa-cost-floor.json'
    recorded_floor=(amount(json.loads(floor_path.read_text())['upper_usd'])
                    if floor_path.exists() else Decimal('0'))
    family_total=total+excluded_own
    if family_total < max(declared_floor,recorded_floor):
        raise ValueError('Historical spend is missing or has decreased')
    save(floor_path,{'upper_usd':str(family_total)})
    floor_path.chmod(0o600)
    return total


def restore_cache(args, seed: str, proposal: str) -> tuple[dict, list]:
    """Reuse exact recorded executions; never reset the request ledger."""
    from optimize.bound_rollout import BoundRollout
    from evaluation.scenario import load_scenario
    rows = json.loads((args.output/'results.json').read_text())
    cache = {}
    for row in rows:
        sid, ih = row['scenario_id'], row['instruction_sha256']
        if sid not in TRAIN+VAL or ih not in {digest(seed),digest(proposal)}:
            raise ValueError('Checkpoint scope mismatch')
        item = json.loads((args.output/'rollouts'/row['run_id']/'result.json').read_text())
        record = BoundRollout(**item['bound'])
        enriched = {**item['summary'], 'candidate':'seed' if ih==digest(seed) else 'proposal',
                    'partition':'train' if sid in TRAIN else 'val'}
        if (record.scenario_id != sid or record.instruction_sha256 != ih
                or record.question_sha256 != digest(load_scenario(sid).question)
                or record.score != row['strict_pass'] or enriched != row or (sid,ih) in cache):
            raise ValueError('Checkpoint binding mismatch')
        cache[(sid,ih)] = record
    unused = [p for p in (args.output/'rollouts').iterdir() if p.name not in {r['run_id'] for r in rows}]
    if unused:
        # Narrow recovery of the observed first-proposal failure: execution
        # never returned an answer, so neither prediction nor scoring existed.
        # GEPA evaluates the child in the same minibatch order as its parent;
        # no child row yet => its ID is the first saved reflection training ID.
        if len(unused)!=1 or any(r['candidate']=='proposal' for r in rows):
            raise ValueError('Unrecognized incomplete checkpoint')
        folder = unused[0]
        fatal = json.loads((folder/'result.json').read_text())
        feedback = json.loads((args.output/'reflection-input.private.json').read_text())['training_feedback']
        budget = Budget(args.output/'budget.json').snapshot()
        last = budget['requests'][-1]
        if (fatal != {'fatal':'ExceptionGroup'} or (folder/'prediction.private.json').exists()
                or (folder/'score.private.json').exists() or last.get('output_tokens')!=64000
                or sum(r['stage']=='reflection' for r in budget['requests'])!=1
                or {r['scenario_id'] for r in feedback}!=set(TRAIN)):
            raise ValueError('Incomplete execution cannot be safely classified')
        sid = feedback[0]['scenario_id']
        record = BoundRollout(sid,digest(proposal),digest(load_scenario(sid).question),
                              digest(''),0.0,(0,0,0),'agent_error')
        row = {'run_id':folder.name,'scenario_id':sid,'instruction_sha256':digest(proposal),
               'status':'agent_error','strict_pass':0.0,'elapsed_seconds':None,
               'candidate':'proposal','partition':'train','error_categories':[],
               'recovered_execution_failure':True,'exception_class':'ExceptionGroup'}
        save(folder/'failure-before-recovery.json',fatal)
        save(folder/'result.json',{'summary':row,'bound':asdict(record)})
        rows.append(row)
        cache[(sid,digest(proposal))] = record
        save(args.output/'results.json',rows)
    return cache,rows


def controller(args, payload):
    if not args.output.name.startswith('gepa-one-round-'):
        raise ValueError('Output directory must use the gepa-one-round- prefix')
    with experiment_lock(args.output.parent):
        _controller(args,payload)


def _controller(args, payload):
    config_path = getattr(args, 'api_config', None)
    if config_path is None:
        raise ValueError('Explicit API configuration required before a paid controller can start')
    config = APIConfig.load(config_path)
    from dotenv import dotenv_values
    from evaluation.scenario import read_splits, load_scoring_metadata
    from optimize.bound_rollout import BoundRollout
    import requests
    if args.output.exists() and not args.resume:
        raise ValueError('Use a fresh run directory')
    if args.resume:
        budget = Budget(args.output/'budget.json', api_config=config)
        budget.carry_prior(previous_upper_bound(args.output.parent,exclude_round=args.output))
        state = budget.snapshot()
        if Decimal(state['round_limit_usd'])!=2 or Decimal(state['total_limit_usd'])!=20:
            raise ValueError('Checkpoint budget mismatch')
        prior = Decimal(state['prior_upper_usd'])
        old_summary = args.output/'summary.json'
        if old_summary.exists():
            save(args.output/'summary-before-resume.json',json.loads(old_summary.read_text()))
    else:
        prior = previous_upper_bound(args.output.parent)
        args.output.mkdir(mode=0o700, parents=True)
        budget = Budget.create(args.output/'budget.json', prior_upper=str(prior), api_config=config)
    os.environ.update(SCENARIO_DATA_DIR=str(args.data), ASSETOPSBENCH_DIR=str(args.repo))
    split = read_splits()
    if not set(TRAIN) <= set(map(str, split['train'])) or not set(VAL) <= set(map(str, split['val'])):
        raise ValueError('Approved IDs do not match the frozen split')
    for sid in TRAIN + VAL:
        for name in ('manifest.json', 'question.txt', 'groundtruth.txt'):
            if not (args.data/f'scenario_{sid}'/name).is_file():
                raise ValueError('Missing approved scenario input')
        method = ((load_scoring_metadata(sid) or {}).get('scenario_meta') or {}).get('scoring_method')
        if method and method not in {'static_json', 'fcc', 'fmea'}:
            raise ValueError('Unsupported scoring method')
    env = {**os.environ, **{k:v for k,v in dotenv_values(args.repo/'.env').items() if v is not None}}
    env.pop('PYTHONPATH', None)
    env.pop('AOB_READONLY', None)
    for name in ('OPENAI_API_KEY', 'TOKENROUTER_API_KEY', 'ANTHROPIC_API_KEY', 'LITELLM_API_KEY'):
        env[name] = ''
    env.update(COUCHDB_USER='hpmlgepa', COUCHDB_USERNAME='hpmlgepa', COUCHDB_PASSWORD=secrets.token_hex(16),
        COUCHDB_URL='http://127.0.0.1:15994', SCENARIOS_DATA_DIR=str(args.data),
        SCENARIO_DATA_DIR=str(args.data), ASSETOPSBENCH_DIR=str(args.repo),
        GEPA_PRIVATE_OUT_DIR=str(args.output), WANDB_MODE='offline', OTEL_SDK_DISABLED='true',
        OTEL_EXPORTER_OTLP_ENDPOINT='', OTEL_EXPORTER_OTLP_TRACES_ENDPOINT='')
    base = [str(args.repo/'.venv/bin/python'), str(Path(__file__).resolve()),
            '--repo', str(args.repo), '--data', str(args.data), '--output', str(args.output)]
    describe = subprocess.run(base+['--action', 'describe'], input='{}', text=True,
        cwd=args.repo, env=env, capture_output=True, check=True, timeout=30)
    description = json.loads(describe.stdout)
    seed = description['instruction']
    if args.resume:
        old = json.loads((args.output/'configuration.json').read_text())
        if (old['model']!=config.model or old.get('api_config', config.to_dict())!=config.to_dict()
                or old['seed_prompt_sha256']!=description['seed_prompt_sha256']
                or old['train_ids']!=list(TRAIN) or old['validation_ids']!=list(VAL)
                or old['baseline_commit']!=description['baseline_commit']):
            raise ValueError('Checkpoint protocol mismatch')
    else:
        save(args.output/'seed.private.json', description)
    save(args.output/('resume-configuration.json' if args.resume else 'configuration.json'), {
        **{k:v for k,v in description.items() if k != 'instruction'}, 'model': config.model,
        'api_config': config.to_dict(),
        'train_ids': TRAIN, 'validation_ids': VAL, 'max_proposals': 1,
        'max_rollouts': 12, 'max_turns': 30, 'scenario_timeout_seconds': 600,
        'round_limit_usd': 2, 'total_limit_usd': 20, 'prior_upper_usd': str(prior),
        'source_hashes': {p.name:digest(p.read_text()) for p in (
            Path(__file__), Path(__file__).with_name('shared_budget.py'),
            Path(__file__).with_name('api_config.py'),
            Path(__file__).parents[1]/'optimize/bound_rollout.py')},
        'temperature': 'provider default', 'sdk_retries': 0,
        'pricing_source': config.pricing_source,
    })
    cache = {}
    rows = []
    saved_proposal = None
    if args.resume:
        loaded = subprocess.run(base+['--action','load'],cwd=args.repo,env=env,
            input='{}',text=True,capture_output=True,check=True,timeout=30)
        saved_proposal = json.loads(loaded.stdout)['instruction']
        cache,rows = restore_cache(args,seed,saved_proposal)
    progress = sys.stdout
    def rollout(sid, instruction):
        if sid not in TRAIN + VAL:
            raise ValueError('Unapproved scenario ID')
        key = (sid, digest(instruction))
        if key in cache:
            return cache[key]
        if len(rows) >= 12:
            raise RuntimeError('Rollout ceiling reached')
        run_id = uuid.uuid4().hex
        folder = args.output/'rollouts'/run_id
        (folder/'workspace').mkdir(parents=True)
        save(folder/'request.json',{'scenario_id':sid,'instruction_sha256':key[1],'run_id':run_id})
        with (folder/'load.private.log').open('w') as log:
            subprocess.run([str(args.repo/'.venv/bin/python'), '-m', 'couchdb.init_data', sid, '--reset'],
                cwd=args.repo, env=env, stdout=log, stderr=log, timeout=120, check=True)
        child_env = {**env, 'AGENT_TRAJECTORY_DIR': str(folder/'trajectories')}
        started = time.perf_counter()
        timed_out = False
        proc = None
        try:
            with (folder/'agent.private.log').open('w') as log:
                proc = subprocess.Popen(base+['--action', 'rollout', '--sid', sid, '--run-id', run_id],
                    cwd=args.repo, env=child_env, stdin=subprocess.PIPE, stdout=log, stderr=log,
                    text=True, start_new_session=True)
                try:
                    proc.communicate(json.dumps({'api_key': payload['api_key'], 'instruction': instruction}), timeout=600)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    terminate_child(proc)
            if timed_out:
                from evaluation.scenario import load_scenario
                bound = BoundRollout(sid, digest(instruction), digest(load_scenario(sid).question),
                                     digest(''), 0.0, (0,0,0), 'timeout')
                summary = {'scenario_id': sid, 'run_id': run_id, 'status': 'timeout',
                           'instruction_sha256': digest(instruction), 'strict_pass': 0,
                           'elapsed_seconds': time.perf_counter()-started}
            else:
                result = json.loads((folder/'result.json').read_text())
                if 'fatal' in result:
                    if result['fatal'] == 'BudgetExceeded':
                        raise BudgetExceeded('API budget boundary reached')
                    raise RuntimeError('Rollout stopped before trustworthy scoring')
                summary = result['summary']
                bound = BoundRollout(**result['bound'])
                if (summary['run_id'] != run_id or summary['scenario_id'] != sid
                        or bound.scenario_id != sid or bound.instruction_sha256 != key[1]):
                    raise ValueError('Child rollout binding mismatch')
            summary['candidate'] = 'seed' if instruction == seed else 'proposal'
            summary['partition'] = 'train' if sid in TRAIN else 'val'
            rows.append(summary)
            cache[key] = bound
            print(json.dumps(summary), file=progress, flush=True)
            save(args.output/'results.json', rows)
            return bound
        finally:
            terminate_child(proc)
            cleanup_workspaces(folder/'workspace')

    def reflect(instruction, safe):
        if args.resume:
            previous = json.loads((args.output/'reflection-input.private.json').read_text())
            if instruction!=seed or previous['training_feedback']!=safe:
                raise ValueError('Checkpoint reflection input mismatch')
            return saved_proposal  # replay the single proposal, no new API call
        save(args.output/'reflection-input.private.json', {'instruction': instruction, 'training_feedback': safe})
        response = asyncio.run(request_reflection(payload['api_key'], budget, instruction, safe))
        if response.choices[0].finish_reason != 'stop':
            raise ValueError('Reflection did not finish')
        proposed = json.loads(response.choices[0].message.content)
        instruction = apply_reflection_edits(instruction, proposed)
        save(args.output/'candidate-edits.private.json', proposed)
        # The worker validates/pins the full prompt before persisting a candidate.
        subprocess.run(base+['--action','save'], cwd=args.repo, env=env,
            input=json.dumps({'instruction':instruction}), text=True, capture_output=True, check=True, timeout=30)
        return instruction

    proposer = OneProposal(reflect)
    # A hard-killed resume must not leave an old terminal summary that a later
    # controller mistakes for a closed, immutable historical ledger.
    save(args.output/'summary.json',{'status':'running'})
    db_name = 'hpml-gepa-'+uuid.uuid4().hex[:12]
    subprocess.run(['docker','run','-d','--name',db_name,'-p','127.0.0.1:15994:5984',
                    '-e','COUCHDB_USER','-e','COUCHDB_PASSWORD','couchdb:3.5'],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    status = 'completed'
    try:
        auth = (env['COUCHDB_USER'], env['COUCHDB_PASSWORD'])
        for _ in range(30):
            try:
                if requests.get(env['COUCHDB_URL']+'/_up', auth=auth, timeout=2).ok:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise RuntimeError('Database did not start')
        for name in ('_users','_replicator','_global_changes'):
            requests.put(env['COUCHDB_URL']+'/'+name, auth=auth, timeout=10).raise_for_status()
        with (args.output/'gepa.private.log').open('w') as log, redirect_stdout(log), redirect_stderr(log):
            optimize_once(seed, rollout, proposer)
        if proposer.candidate is None:
            status = 'no_candidate'
    except BudgetExceeded:
        status = 'budget_exceeded'
    except (KeyboardInterrupt, SystemExit):
        status = 'interrupted'
        raise
    except Exception as exc:
        status = 'stopped_'+type(exc).__name__
    finally:
        subprocess.run(['docker','stop','-t','3',db_name], stdout=subprocess.DEVNULL, check=False)
        costs = budget.snapshot()
        validation = {name:[r for r in rows if r['partition']=='val' and r['candidate']==name]
                      for name in ('seed','proposal')}
        complete = all(len(v)==3 for v in validation.values())
        passed = {name:sum(r['strict_pass'] for r in v) for name,v in validation.items()}
        summary = {'status':status, 'proposal_requests':sum(r['stage']=='reflection' for r in costs['requests']), 'completed_rollouts':len(rows),
                   'validation_complete':complete, 'validation_passed':passed,
                   'retain':('proposal' if passed['proposal']>passed['seed'] else 'seed') if complete else None,
                   'round_upper_usd':costs['charged_upper_usd'], 'cumulative_upper_usd':costs['cumulative_upper_usd'],
                   'api_requests':len(costs['requests']),
                   'requests_without_usage':sum(r['status']!='settled' for r in costs['requests'])}
        save(args.output/'summary.json', summary)
        # Preserve a monotone history floor even if the latest directory is
        # subsequently moved/deleted; it is checked, never added as extra spend.
        previous_upper_bound(args.output.parent)
        print(json.dumps(summary), file=progress, flush=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    for name in ('repo','data','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--action', choices=('controller','describe','rollout','save','load'), default='controller')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--api-config',type=Path,
        help='Explicit key-free provider/model/pricing JSON, required for controller including resume')
    parser.add_argument('--sid', choices=TRAIN+VAL)
    parser.add_argument('--run-id')
    args = parser.parse_args()
    payload = json.load(sys.stdin)
    if args.action == 'describe':
        print(json.dumps(baseline_description()))
    elif args.action == 'save':
        from optimize.gepa_artifacts import save_candidate
        save_candidate(args.output/'candidate.private.json', payload['instruction'])
    elif args.action == 'load':
        from optimize.gepa_artifacts import load_candidate
        print(json.dumps({'instruction':load_candidate(args.output/'candidate.private.json')}))
    elif args.action == 'rollout':
        try:
            child_rollout(args, payload)
        except Exception as exc:
            save(args.output/'rollouts'/args.run_id/'result.json', {'fatal':type(exc).__name__})
            save(args.output/'rollouts'/args.run_id/'exception-types.json',
                 {'leaf_types':[type(leaf).__name__ for leaf in exception_leaves(exc)]})
            raise
    else:
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted)
        controller(args, payload)


if __name__ == '__main__':
    main()
