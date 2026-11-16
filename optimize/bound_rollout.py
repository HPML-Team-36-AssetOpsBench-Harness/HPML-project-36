"""Bind one synchronous execution and its score before exposing training feedback."""

from dataclasses import dataclass
import hashlib

from evaluation.scenario import load_scenario, read_splits


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class RolloutExecutionError(RuntimeError):
    """An execution failure, not a loader, configuration or scorer failure."""


@dataclass(frozen=True)
class BoundRollout:
    scenario_id: str
    instruction_sha256: str
    question_sha256: str
    answer_sha256: str
    score: float
    tool_counts: tuple[int, int, int]
    status: str = 'completed'

    def training_feedback(self) -> dict:
        if self.scenario_id not in {str(sid) for sid in read_splits()['train']}:
            raise ValueError('Only training rollouts may produce reflection feedback')
        return {'scenario_id': self.scenario_id, 'score': self.score,
                'feedback': ('The execution did not complete.' if self.status != 'completed'
                             else 'The answer passed.' if self.score else 'The answer did not pass.'),
                'tool_counts': dict(zip(('mcp', 'code', 'other'), self.tool_counts))}


def run_bound(scenario_id: str, instruction: str, execute, score) -> BoundRollout:
    """Load by ID, execute once and immediately score that exact returned answer.

    execute(question, instruction) is a trusted synchronous runner callback;
    score(scenario_id, answer) returns upstream scoring details. Timeouts and
    RolloutExecutionError become zero-score records; other exceptions stop this call. No external result queue or caller-supplied score is accepted.
    This guards accidental mismatches, not a dishonest callback. Test access
    remains blocked by the scenario loader's default gate.
    """
    scenario_id = str(scenario_id)
    scenario = load_scenario(scenario_id)
    if str(scenario.id) != scenario_id:
        raise ValueError('Loaded scenario ID mismatch')
    def failed(status):
        return BoundRollout(scenario_id, _hash(instruction), _hash(scenario.question),
                            _hash(''), 0.0, (0, 0, 0), status)
    try:
        result = execute(scenario.question, instruction)
    except TimeoutError:
        return failed('timeout')
    except RolloutExecutionError:
        return failed('agent_error')
    if result.question != scenario.question:
        raise ValueError('Returned question does not match the requested scenario')
    answer = result.answer
    if answer is None or (isinstance(answer, str) and not answer.strip()):
        return failed('no_answer')
    scored = score(scenario_id, answer)
    configuration_errors = {'invalid_scenario_meta', 'invalid_ground_truth'}
    if any(scored.get(key) in configuration_errors for key in ('error', 'parse_error')):
        raise ValueError('Scoring configuration or reference data is invalid')
    passed = scored.get('official_passed')
    if type(passed) is not bool:
        raise ValueError('Scorer must return a boolean official_passed flag')
    counts = {'mcp': 0, 'code': 0, 'other': 0}
    for turn in result.trajectory.turns:
        for call in turn.tool_calls:
            key = 'code' if call.name == 'code_exec' else 'mcp' if '__' in call.name else 'other'
            counts[key] += 1
    return BoundRollout(scenario_id, _hash(instruction), _hash(scenario.question),
                        _hash(answer), float(passed), tuple(counts.values()))
