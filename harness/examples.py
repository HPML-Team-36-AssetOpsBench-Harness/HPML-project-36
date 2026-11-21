"""Worked examples for small models (--worked-examples): training questions that a stronger
model answered correctly, with the counting code it wrote.

The pool comes from earlier training runs of the same harness (Sonnet 5 runs first, then Opus 5),
and keeps only training-split scenarios whose answer scored at least MIN_CLOSENESS, taking each
scenario from the first run in the list that answered it that well. Examples are
picked by word overlap with the question, and a scenario never sees its own example, so the
training check is leave-one-out. Validation and test scenarios are never in the pool.
"""

from __future__ import annotations

import functools
import json
import re

from common.paths import out_dir
from evaluation.scenario import load_scenario, load_split
from harness.aggregate import clean_code

MIN_CLOSENESS = 0.9
DEFAULT_RUNS = ("s3_sonnet_train_scheme,s6_sonnet_tagcheck_train,s5_sonnet_train_scheme_noterms,"
                "s5_sonnet_train_scheme_noguide,s7_sonnet_train_review,s1_sonnet_train_dict,s2_opus_train_v1tags")
MAX_CODE_LINES = 120
_WORD = re.compile(r"[a-z]+")


@functools.lru_cache(maxsize=None)
def load_pool(runs: str = DEFAULT_RUNS, min_closeness: float = MIN_CLOSENESS) -> tuple:
    """(scenario id, question, code) for each training scenario some run answered well.
    `runs` is a comma-separated list in order of preference."""
    train = set(load_split("train"))
    chosen: dict[str, tuple] = {}
    for run_name in [r.strip() for r in runs.split(",") if r.strip()]:
        run = out_dir() / run_name
        for line in (run / "summary.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            sid = str(r["scenario_id"])
            if sid in chosen or sid not in train or r.get("error") or (r.get("closeness") or 0) < min_closeness:
                continue
            code = clean_code(json.loads((run / f"{sid}_r{int(r.get('rep', 0))}.json").read_text(encoding="utf-8"))
                              .get("code") or "")
            if code.strip() and len(code.splitlines()) <= MAX_CODE_LINES:
                chosen[sid] = (sid, load_scenario(sid).question, code)
    return tuple(chosen[sid] for sid in sorted(chosen, key=int))


def _words(text: str, stop: set[str]) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2 and w not in stop}


def pick(question: str, pool: tuple, k: int, exclude: str | None = None, stop: set[str] = frozenset()) -> list:
    """The k pool entries whose questions share the most words with `question` (Jaccard)."""
    q = _words(question, stop)
    scored = []
    for sid, other, code in pool:
        if sid == str(exclude):
            continue
        o = _words(other, stop)
        scored.append((len(q & o) / max(1, len(q | o)), -int(sid), sid, other, code))
    scored.sort(reverse=True)
    return [(sid, other, code) for _, _, sid, other, code in scored[:k]]


def examples_text(examples: list) -> str:
    if not examples:
        return ""
    parts = ["\n\n## Worked examples\nTraining questions that a stronger model answered correctly, with its counting "
             "code. They show how earlier questions were mapped onto the tags. Your question may differ: follow "
             "your question, not the examples."]
    for i, (_, question, code) in enumerate(examples, start=1):
        parts.append(f"### Example {i}\nQuestion: {question}\n```python\n{code}\n```")
    return "\n\n".join(parts)
