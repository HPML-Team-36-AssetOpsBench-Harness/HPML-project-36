"""Bind one synchronous execution and its score before exposing training feedback."""

from dataclasses import dataclass
import hashlib
import re

from evaluation.scenario import load_scenario, read_splits

ERROR_CATEGORIES = frozenset({'value_mismatch', 'output_structure_mismatch', 'code_name_error'})


def _code_name_error(output: str) -> bool:
    """Recognize Stirrup's shell envelope; unknown formats remain unlabelled.

    The upstream envelope embeds unescaped shell text, so parse its fixed
    section boundaries rather than requiring well-formed XML.
    """
    match = re.fullmatch(
        r'<shell_results>\s*<exit_code>(-?\d+)</exit_code>\s*'
        r'<stdout>.*</stdout>\s*<stderr>(.*)</stderr>\s*</shell_results>',
        output.strip(), flags=re.DOTALL,
    )
    if match is None or int(match.group(1)) == 0:
        return False
    stderr = match.group(2)
    return ('Traceback (most recent call last):' in stderr
            and re.search(r'^NameError:', stderr, flags=re.MULTILINE) is not None)


def _error_categories(scored: dict, calls: list, passed: bool) -> tuple[str, ...]:
    """Reduce trusted scorer/tool evidence to fixed labels, never free text."""
    categories = set()
    # These counters describe ordinary static_json structures. CAR/FCC/FMEA
    # use different semantics; leave unsupported answer diagnoses unlabelled.
    if (not passed and scored.get('official_scorer', 'static_json') == 'static_json'
            and scored.get('mode_key_match') is None):
        if any(isinstance(scored.get(key), list) and scored[key]
               for key in ('missing_keys', 'extra_keys')):
            categories.add('output_structure_mismatch')
        if scored.get('match') == 'numeric':
            # Missing keys are structural errors, not failed present values.
            values = scored.get('tolerance_values')
            missing = scored.get('missing_keys', [])
            if isinstance(values, list) and any(
                isinstance(value, dict) and isinstance(value.get('key'), str)
                and value['key'] not in missing and value.get('accepted') is False
                for value in values
            ):
                categories.add('value_mismatch')
        else:
            matched, exact = scored.get('matched_keys'), scored.get('exact_value_matches')
            if type(matched) is int and type(exact) is int and 0 <= exact < matched:
                categories.add('value_mismatch')
    for call in calls:
        output = getattr(call, 'output', None)
        if call.name == 'code_exec' and isinstance(output, str) and _code_name_error(output):
            categories.add('code_name_error')
    return tuple(sorted(categories))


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
    error_categories: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # JSON roundtrips produce lists; copy into an immutable, allowlisted tuple.
        if (not isinstance(self.error_categories, (list, tuple))
                or any(type(tag) is not str or tag not in ERROR_CATEGORIES
                       for tag in self.error_categories)):
            raise ValueError('Invalid error categories')
        object.__setattr__(self, 'error_categories', tuple(sorted(set(self.error_categories))))

    def training_feedback(self) -> dict:
        if self.scenario_id not in {str(sid) for sid in read_splits()['train']}:
            raise ValueError('Only training rollouts may produce reflection feedback')
        return {'scenario_id': self.scenario_id, 'score': self.score,
                'feedback': ('The execution did not complete.' if self.status != 'completed'
                             else 'The answer passed.' if self.score else 'The answer did not pass.'),
                'tool_counts': dict(zip(('mcp', 'code', 'other'), self.tool_counts)),
                'error_categories': list(self.error_categories)}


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
    calls = [call for turn in result.trajectory.turns for call in turn.tool_calls]
    for call in calls:
        key = 'code' if call.name == 'code_exec' else 'mcp' if '__' in call.name else 'other'
        counts[key] += 1
    categories = (_error_categories(scored, calls, passed)
                  if scenario_id in {str(sid) for sid in read_splits()['train']} else ())
    return BoundRollout(scenario_id, _hash(instruction), _hash(scenario.question),
                        _hash(answer), float(passed), tuple(counts.values()),
                        error_categories=categories)
