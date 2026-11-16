"""Restricted synthetic reflection records and private candidate artifacts.

These helpers do not authorize external sharing, run an agent, or score data.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

from evaluation.scenario import read_splits
from optimize.stirrup_prompt import BASELINE_COMMIT, BASELINE_PROMPT_SHA256, injected_runner_class

CONFIGURATION = {'code_enabled': True, 'code_backend': 'docker', 'max_turns': 30}
FEEDBACK = {'correct': 'The answer passed.', 'incorrect': 'The answer did not pass.',
            'execution_error': 'The execution did not complete.'}


def reflective_record(observation, *, score: float, feedback_code: str) -> dict:
    """Build a minimal train-only record; never include raw question or tool content.

    The caller must bind the scenario ID to its actual rollout before calling.
    Split validation cannot prove that an arbitrary result belongs to that ID.
    """
    scenario_id = str(observation.scenario_id)
    if scenario_id not in {str(item) for item in read_splits()['train']}:
        raise ValueError('Reflection is permitted for training scenario IDs only')
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score) or score not in (0, 1):
        raise ValueError('score must be a binary pass indicator')
    if feedback_code not in FEEDBACK:
        raise ValueError('Unsupported feedback code')
    if score != int(feedback_code == 'correct'):
        raise ValueError('Score and feedback code are inconsistent')
    counts = {'mcp': 0, 'code': 0, 'other': 0}
    for turn in observation.result.trajectory.turns:
        for call in turn.tool_calls:
            name = call.name
            kind = 'code' if name == 'code_exec' else 'mcp' if '__' in name else 'other'
            counts[kind] += 1
    return {'scenario_id': scenario_id, 'score': float(score), 'feedback': FEEDBACK[feedback_code],
            'tool_counts': counts}


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _private_path(path: Path) -> Path:
    raw = os.environ.get('GEPA_PRIVATE_OUT_DIR')
    if not raw or not Path(raw).is_absolute():
        raise ValueError('Set an absolute GEPA_PRIVATE_OUT_DIR')
    root = Path(raw).resolve(strict=True)
    info = root.stat()
    if not root.is_dir() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError('The configured private directory must be owned by the user and private')
    path = Path(path).expanduser().resolve()
    if path.parent != root:
        raise ValueError('Candidate must be directly inside the configured private directory')
    env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    env['LC_ALL'] = 'C'
    result = subprocess.run(['git', '-C', str(root), 'rev-parse', '--git-dir'],
                            capture_output=True, text=True, env=env)
    if result.returncode == 0:
        raise ValueError('The configured private directory must be outside every Git repository')
    if result.returncode != 128 or 'not a git repository' not in result.stderr.lower():
        raise ValueError('Could not verify the private directory Git boundary')
    return path


def _verified_prompt(instruction: str) -> str:
    """Construct a full prompt through the runner's pinned baseline checks."""
    runner = injected_runner_class()(instruction=instruction, **CONFIGURATION)
    return runner._build_system_prompt()


def save_candidate(path: Path, instruction: str) -> None:
    """Atomically save a candidate after validating the pinned Stirrup runner."""
    path = _private_path(path)
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('instruction must be nonempty text')
    full_prompt = _verified_prompt(instruction)
    document = {'schema_version': 1, 'baseline_commit': BASELINE_COMMIT,
                'baseline_prompt_sha256': BASELINE_PROMPT_SHA256,
                'configuration': dict(CONFIGURATION), 'instruction': instruction,
                'instruction_sha256': _digest(instruction), 'full_prompt_sha256': _digest(full_prompt)}
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.gepa-candidate-')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            json.dump(document, stream, ensure_ascii=False)
            stream.write('\n')
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def load_candidate(path: Path) -> str:
    """Validate a private candidate and reconstruct its prompt with the pinned runner."""
    path = _private_path(path)
    try:
        document = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(document, dict) or type(document.get('schema_version')) is not int or document['schema_version'] != 1:
            raise ValueError('Unsupported candidate schema')
        if (document.get('baseline_commit') != BASELINE_COMMIT or
            document.get('baseline_prompt_sha256') != BASELINE_PROMPT_SHA256 or
            document.get('configuration') != CONFIGURATION):
            raise ValueError('Candidate baseline provenance mismatch')
        instruction = document['instruction']
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError('Invalid candidate instruction')
        if document.get('instruction_sha256') != _digest(instruction):
            raise ValueError('Candidate instruction hash mismatch')
        if document.get('full_prompt_sha256') != _digest(_verified_prompt(instruction)):
            raise ValueError('Candidate full prompt hash mismatch')
        return instruction
    except (json.JSONDecodeError, KeyError, TypeError, UnicodeError) as exc:
        raise ValueError('Invalid candidate artifact') from exc
