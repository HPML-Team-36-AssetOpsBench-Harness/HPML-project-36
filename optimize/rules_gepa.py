"""Step 2b: GEPA on counting conventions (how to read a question), not on the prompt.

The component is a short list of general conventions appended to the guidelines the code
writer sees: for example what the unit of counting is, whether a note can count in several
groups, or whether the question's word lists or the tag classes decide a category. Scoring
a candidate re-runs the code writer on training scenarios, so unlike the term edits it costs
model calls; runs are cached per (scenario, rules), and the loop uses no explore rounds to
keep it cheap. The learned rules are then tested with the full program on validation.

Guards:
- Kind B left out, as in optimize/knowledge_gepa.py.
- Rules may not contain digits (no answers, ids or counts), at most 8 rules.
- The final rules are compared with no rules on every training scenario, and kept only if
  they help at least 2 more scenarios than they hurt. Validation is the real check.

    uv run python -m optimize.rules_gepa --run s1_sonnet_train_dict \
        --task-model anthropic/claude-sonnet-5 --tag-model anthropic/claude-sonnet-5 \
        --dictionary-model anthropic/claude-sonnet-5 --dictionary-edits <kgepa run>/dictionary_edits.txt \
        --reflection-model anthropic/claude-sonnet-5 --max-metric-calls 100 --name rgepa1

Outputs go to HARNESS_OUT_DIR/<name>/.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
import threading
from concurrent.futures import ThreadPoolExecutor

import dspy
import gepa
from gepa.core.adapter import EvaluationBatch

import common.paths  # noqa: F401 - loads .env
from common.adapter import StaticFirstAdapter
from common.cost import cost, usd
from common.lm import make_lm
from common.paths import out_dir
from evaluation.aob_scorer import official_scores
from evaluation.score import summarize
from harness.dictionary import dictionary_tags
from harness.label_once import LabelOnceProgram, build_rows, term_tags
from harness.program import load_guidelines, load_reference
from harness.records import load_records
from optimize.knowledge_gepa import Example, _direction, load_examples

MAX_RULES = 8


class ProposeCountingRules(dspy.Signature):
    """You maintain a short list of counting conventions for code that answers questions
    about maintenance work-order notes. The notes are tagged in the MaintIE style, and the
    answer keys were produced by counting over the MaintIE expert annotations with the
    experts' conventions, using the reference and guidelines.

    You see training questions whose answers came out wrong: each answer key's expected
    value, the value produced and whether it was too high or too low, the code that produced
    it, and how the tags treat the question's words. Work out which convention the experts'
    counting followed that the code missed (for example: what the unit of counting is,
    whether a note can count in several groups, whether the tag classes or the question's
    word lists decide a category, what an empty category means), and write it as a general
    rule that holds for any question.

    Rules are short and general; never mention a specific question, number, id or answer,
    and never use digits. Keep earlier rules unless the feedback shows they hurt. Return at
    most 8 rules, one per line, each starting with "- "."""

    reference: str = dspy.InputField(desc="MaintIE scheme: entity classes with definitions and examples.")
    guidelines: str = dspy.InputField(desc="MaintIE annotation guidelines the experts followed.")
    current_rules: str = dspy.InputField(desc="Current conventions, one per line (empty at first).")
    feedback: str = dspy.InputField(desc="Training questions with wrong answers, the code, and how the tags treat their words.")
    new_rules: str = dspy.OutputField(desc="The full new list of conventions, one per line, each starting with '- '.")


def parse_rules(text: str) -> str:
    rules = [ln.strip() for ln in (text or "").splitlines() if ln.strip().startswith("- ")]
    rules = [r for r in rules if not re.search(r"\d", r) and len(r) <= 400]
    return "\n".join(rules[:MAX_RULES])


class RulesAdapter:
    """GEPA adapter: one component, 'counting_rules'. Evaluations cost model calls."""

    def __init__(self, examples: list[Example], args, reflection_lm, log_path, threads: int = 4):
        self.examples = {e.sid: e for e in examples}
        self.a = args
        self.edits = open(args.dictionary_edits, encoding="utf-8").read() if args.dictionary_edits else None
        self.reference, self.guidelines = load_reference(), load_guidelines()
        self.reflection_lm = reflection_lm
        self.propose = dspy.Predict(ProposeCountingRules)
        self.log_path = log_path
        self.threads = threads
        self.task_tokens = {"in": 0, "out": 0, "read": 0, "write": 0, "calls": 0}
        self._runs: dict[tuple[str, str], tuple[str, str]] = {}
        self._scores: dict[tuple[str, str], dict] = {}
        self.full: dict[str, dict[str, float]] = {}  # rules -> {sid: closeness}, from full evaluations
        self._lock = threading.Lock()
        self._rows = None

    def rows(self) -> list[dict]:
        if self._rows is None:
            sid = next(iter(self.examples))
            if self.a.tags_file:
                from harness.label_once import load_tags_file
                tags = load_tags_file(self.a.tags_file)
            else:
                tags = dictionary_tags(sid, self.a.tag_model, self.a.dictionary_model)
            self._rows = build_rows(load_records(sid), tags)
        return self._rows

    def _run(self, ex: Example, rules: str) -> tuple[str, str]:
        key = (ex.sid, rules)
        with self._lock:
            if key in self._runs:
                return self._runs[key]
        lm = make_lm(self.a.task_model, max_tokens=32000)
        program = LabelOnceProgram(tag_model=self.a.tag_model, dictionary_model=self.a.dictionary_model,
                                   dictionary_edits=self.edits, counting_rules=rules or None,
                                   tags_file=self.a.tags_file)
        try:
            with dspy.context(lm=lm, adapter=StaticFirstAdapter()):
                pred = program(scenario_id=ex.sid, question=ex.question)
            out = (pred.answer, pred.code)
        except Exception:  # noqa: BLE001 - a failed run scores 0
            out = ("", "")
        with self._lock:
            self._runs[key] = out
            t = self.task_tokens
            t["in"] += lm.input_tokens
            t["out"] += lm.output_tokens
            t["read"] += lm.cache_read_tokens
            t["write"] += lm.cache_write_tokens
            t["calls"] += lm.calls
        return out

    def _score_many(self, pairs: list[tuple[str, str]]) -> list[dict]:
        todo = [p for p in dict.fromkeys(pairs) if p not in self._scores]
        if todo:
            for p, o in zip(todo, official_scores([(self.examples[s].gold, ans) for s, ans in todo])):
                self._scores[p] = summarize(o)
        return [self._scores[p] for p in pairs]

    def evaluate(self, batch, candidate, capture_traces=False):
        rules = parse_rules(candidate.get("counting_rules", ""))
        with ThreadPoolExecutor(max_workers=self.threads) as pool:
            runs = list(pool.map(lambda ex: self._run(ex, rules), batch))
        scores = self._score_many([(ex.sid, ans) for ex, (ans, _) in zip(batch, runs)])
        if len(batch) == len(self.examples):
            self.full[rules] = {ex.sid: sc["closeness"] for ex, sc in zip(batch, scores)}
        trajectories = None
        if capture_traces:
            trajectories = [{"sid": ex.sid, "answer": ans, "code": code, "score": sc}
                            for ex, (ans, code), sc in zip(batch, runs, scores)]
        return EvaluationBatch(outputs=[r[0] for r in runs], scores=[s["closeness"] for s in scores],
                               trajectories=trajectories)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        records = []
        for traj in eval_batch.trajectories or []:
            sc = traj["score"]
            if sc["closeness"] >= 1:
                continue
            ex = self.examples[traj["sid"]]
            keys = "\n".join(f"- {k['key']}: expected {k['gold']}, produced {k.get('model')} ({_direction(k)})"
                             for k in sc["keys"][:12])
            records.append({"block": f"## Question\n{ex.question}\n\n## Counting code\n{traj['code'][:2500]}\n\n"
                                     f"## Result (closeness {sc['closeness']:.2f})\n{keys}\n\n"
                                     f"## {term_tags(ex.question, self.rows())}"})
        return {"counting_rules": records}

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        blocks = [r["block"] for r in reflective_dataset.get("counting_rules", [])]
        if not blocks:
            return dict(candidate)
        try:
            with dspy.context(lm=self.reflection_lm, adapter=StaticFirstAdapter()):
                raw = self.propose(reference=self.reference, guidelines=self.guidelines,
                                   current_rules=parse_rules(candidate.get("counting_rules", "")),
                                   feedback="\n\n".join(blocks)).new_rules or ""
        except Exception as exc:  # noqa: BLE001 - a failed proposal keeps the current candidate
            raw = f"proposal failed: {type(exc).__name__}"
        rules = parse_rules(raw)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"raw": raw, "parsed": rules}) + "\n")
        return {"counting_rules": rules}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="step 1 training run folder (which scenarios to use)")
    p.add_argument("--task-model", required=True)
    p.add_argument("--tag-model")
    p.add_argument("--dictionary-model")
    p.add_argument("--tags-file", help="use this cached tag file (overrides --tag-model and --dictionary-model)")
    p.add_argument("--dictionary-edits", help="learned term edits to apply (optimize/knowledge_gepa.py)")
    p.add_argument("--reflection-model", required=True)
    p.add_argument("--max-metric-calls", type=int, default=100)
    p.add_argument("--minibatch", type=int, default=3)
    p.add_argument("--name", required=True)
    a = p.parse_args()

    run_dir = out_dir() / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    examples, skipped = load_examples(a.run)
    reflection_lm = make_lm(a.reflection_model, max_tokens=32000)
    adapter = RulesAdapter(examples, a, reflection_lm, run_dir / "proposals.jsonl")
    print(f"{len(examples)} training scenarios; skipped {skipped}", flush=True)

    result = gepa.optimize(seed_candidate={"counting_rules": ""}, trainset=examples, valset=examples,
                           adapter=adapter, max_metric_calls=a.max_metric_calls,
                           reflection_minibatch_size=a.minibatch, run_dir=str(run_dir / "gepa"), seed=0)
    best = parse_rules(result.best_candidate["counting_rules"])
    base = adapter.full.get("") or {}
    if best not in adapter.full:
        adapter.evaluate(examples, {"counting_rules": best})
    with_rules = adapter.full[best]
    helped = [s for s in with_rules if with_rules[s] > base.get(s, 0) + 1e-6]
    hurt = [s for s in with_rules if with_rules[s] < base.get(s, 0) - 1e-6]
    keep = bool(best) and len(helped) - len(hurt) >= 2

    t = adapter.task_tokens
    task_cost = cost(a.task_model, t["in"], t["out"], t["read"], t["write"])
    refl_cost = cost(a.reflection_model, reflection_lm.input_tokens, reflection_lm.output_tokens,
                     reflection_lm.cache_read_tokens, reflection_lm.cache_write_tokens)
    out = {"scenarios": [e.sid for e in examples], "skipped": skipped, "rules": best, "kept": keep,
           "mean_no_rules": st.mean(base.values()) if base else None, "mean_rules": st.mean(with_rules.values()),
           "helped": helped, "hurt": hurt, "candidates": len(result.candidates),
           "per_scenario": {s: {"no_rules": base.get(s), "rules": with_rules[s]} for s in with_rules},
           "task_cost": task_cost, "reflection_cost": refl_cost}
    (run_dir / "result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (run_dir / "counting_rules.txt").write_text((best if keep else "") + "\n", encoding="utf-8")
    print(f"\ncandidates tried: {len(result.candidates)}; cost: task {usd(task_cost)}, reflection {usd(refl_cost)}")
    print(f"mean closeness on {len(examples)} training scenarios: no rules {out['mean_no_rules']}, "
          f"rules {out['mean_rules']:.3f}; helped {len(helped)}, hurt {len(hurt)} -> "
          f"{'kept' if keep else 'not kept'}")
    print("rules:\n" + (best or "(none)"))


if __name__ == "__main__":
    main()
