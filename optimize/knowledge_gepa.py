"""Step 2: GEPA on the knowledge (term -> class edits), not on the prompt.

GEPA evolves a list of edits that sits on top of the term dictionary. Scoring a candidate
costs nothing: apply the edits to the tags, re-run each training scenario's saved counting
code (from a step 1 run) on the new rows, and score with the official scorer. Only the
reflection calls that propose new edits cost money.

Reflection feedback, per scenario: the question, the counting code, each answer key's
expected and produced value with the direction of the error, the term report, and the
terms in play with their current classes. Never which notes are right: we don't know.

Guards:
- Kind B training scenarios are left out, and so are scenarios whose saved answer matches
  no answer key at all (a format problem tags cannot fix).
- Edits must name a term that occurs in the notes and a valid class of the same kind.
- After GEPA, an edit is kept only if it helps at least 2 training scenarios and hurts none
  (free ablation, repeated until stable).
- Leave-one-out estimate: each scenario is scored with only the edits that would still pass
  the 2-scenario rule without it. If the gain is under 0.02, the edits are not worth testing.

    uv run python -m optimize.knowledge_gepa --run s1_sonnet_train_dict \
        --tag-model anthropic/claude-sonnet-5 --dictionary-model anthropic/claude-sonnet-5 \
        --reflection-model anthropic/claude-sonnet-5 --max-metric-calls 400 --name kgepa1

Outputs go to HARNESS_OUT_DIR/<name>/ (private: the edits name terms from the notes).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import dspy
import gepa
from gepa.core.adapter import EvaluationBatch

import common.paths  # noqa: F401 - loads .env
from common.adapter import StaticFirstAdapter
from common.cost import cost, usd
from common.lm import make_lm
from common.paths import out_dir
from evaluation.aob_scorer import official_scores
from evaluation.scenario import load_scenario
from evaluation.score import summarize
from harness.aggregate import AggregationError, answer_text, run_code
from harness.dictionary import (_display, apply_edits, dictionary_tags, format_edits, known_terms, norm,
                                parse_edits)
from harness.label_once import build_rows, term_tags
from harness.program import load_guidelines, load_reference
from harness.records import load_records
from harness.tagging import KINDS, object_classes

KIND_B = {"4", "29", "35", "39", "45", "48", "54", "60", "61"}  # answer key built with another rule
MAX_EDITS = 30
MAX_TERMS_PER_KIND = 50


@dataclass(frozen=True)
class Example:
    sid: str
    question: str
    gold: str
    code: str


class ProposeTermEdits(dspy.Signature):
    """You maintain a short list of corrections to a term dictionary. The dictionary gives
    each word in maintenance work-order notes a MaintIE class, and counting code counts notes
    by those classes. The goal is to tag exactly as the MaintIE expert annotators did.

    You see training questions whose counts came out wrong: each answer key's expected value,
    the value produced and whether it was too high or too low, the code that counted, how the
    tags treat the question's words, and the terms in play with their current classes. Work
    out which terms the experts must have classified differently, and propose corrections the
    scheme and guidelines support (for physical objects: classify by inherent function).

    Corrections are general facts about a term, true in every note, never tuned to one
    question; numbers, ids and answers never belong in them. Keep earlier corrections unless
    the feedback shows they hurt. Return the full list, at most 30 lines, one per line:
    <kind> | <term> -> <full class path>   # short reason
    where kind is objects, activities, states, processes or properties, the term is copied
    exactly from the term lists, and the class is of the same kind."""

    reference: str = dspy.InputField(desc="MaintIE scheme: entity classes with definitions and examples.")
    guidelines: str = dspy.InputField(desc="MaintIE annotation guidelines the experts followed.")
    current_edits: str = dspy.InputField(desc="Current corrections, one per line (empty at first).")
    feedback: str = dspy.InputField(desc="Training questions with wrong counts, the code, and the terms in play.")
    new_edits: str = dspy.OutputField(desc="The full new list of corrections, one per line, with reasons.")


def _direction(k: dict) -> str:
    try:
        g, m = float(k["gold"]), float(k["model"])
    except (TypeError, ValueError, KeyError):
        return "missing or not a number" if k.get("model") in (None, "MISSING") else "different text"
    return "correct" if g == m else ("too high" if m > g else "too low")


class KnowledgeAdapter:
    """GEPA adapter: one component, 'dictionary_edits'."""

    def __init__(self, examples: list[Example], records: list[dict], tags: dict, reflection_lm, log_path, threads=4):
        self.examples = {e.sid: e for e in examples}
        self.records = records
        self.tags = tags
        self.terms = known_terms(tags)
        self.reference, self.guidelines = load_reference(), load_guidelines()
        self.classes = object_classes(self.reference)
        self.reflection_lm = reflection_lm
        self.propose = dspy.Predict(ProposeTermEdits)
        self.log_path = log_path
        self.threads = threads
        self._rows: dict[frozenset, list[dict]] = {}
        self._scores: dict[tuple[str, str], dict] = {}
        self._lock = threading.Lock()

    # ── scoring (free) ──

    def rows_for(self, edits: dict[str, str]) -> list[dict]:
        key = frozenset(edits.items())
        with self._lock:
            if key not in self._rows:
                tags, _ = apply_edits(self.tags, edits)
                self._rows[key] = build_rows(self.records, tags)
            return self._rows[key]

    def _run(self, ex: Example, rows: list[dict]) -> tuple[str, list]:
        try:
            res = run_code(ex.code, rows)
            return answer_text(res["answer"]), res["counted_ids"]
        except AggregationError:
            return "", []

    def _score_many(self, pairs: list[tuple[str, str]]) -> list[dict]:
        todo = [p for p in dict.fromkeys(pairs) if p not in self._scores]
        if todo:
            official = official_scores([(self.examples[sid].gold, ans) for sid, ans in todo])
            for p, o in zip(todo, official):
                self._scores[p] = summarize(o)
        return [self._scores[p] for p in pairs]

    def run_batch(self, sids: list[str], edits: dict[str, str]) -> list[tuple[str, list, dict]]:
        rows = self.rows_for(edits)
        with ThreadPoolExecutor(max_workers=self.threads) as pool:
            runs = list(pool.map(lambda s: self._run(self.examples[s], rows), sids))
        scores = self._score_many([(s, ans) for s, (ans, _) in zip(sids, runs)])
        return [(ans, ids, sc) for (ans, ids), sc in zip(runs, scores)]

    def scores(self, edits: dict[str, str], sids: list[str] | None = None) -> dict[str, float]:
        sids = sids or list(self.examples)
        return {s: r[2]["closeness"] for s, r in zip(sids, self.run_batch(sids, edits))}

    # ── GEPA interface ──

    def evaluate(self, batch, candidate, capture_traces=False):
        edits = parse_edits(candidate.get("dictionary_edits", ""), self.terms, self.classes)
        sids = [ex.sid for ex in batch]
        results = self.run_batch(sids, edits)
        trajectories = None
        if capture_traces:
            trajectories = [{"sid": s, "answer": ans, "counted": ids, "score": sc, "edits": edits}
                            for s, (ans, ids, sc) in zip(sids, results)]
        return EvaluationBatch(outputs=[r[0] for r in results], scores=[r[2]["closeness"] for r in results],
                               trajectories=trajectories)

    def _terms_in_play(self, ex: Example, rows: list[dict]) -> str:
        tokens = set(re.findall(r"[A-Z][A-Za-z]+", ex.code))
        words = set(re.findall(r"[a-z]{3,}", ex.question.lower()))
        counts: dict[tuple[str, str], dict[str, int]] = {}
        for r in rows:
            for kind in KINDS:
                for p in r[kind]:
                    c = counts.setdefault((kind, norm(p["text"])), {})
                    c[p["class"]] = c.get(p["class"], 0) + 1
        lines = []
        for kind in KINDS:
            picked = []
            for (k, term), cls in counts.items():
                if k != kind:
                    continue
                main = max(cls, key=cls.get)
                if set(re.split(r"\s*/\s*", main)) & tokens or set(term.split()) & words:
                    picked.append((sum(cls.values()), term, main))
            picked.sort(reverse=True)
            if picked:
                lines.append(f"{kind}: " + "; ".join(f"{t}: {_display(kind, c)} ({n})"
                                                     for n, t, c in picked[:MAX_TERMS_PER_KIND]))
        return "\n".join(lines) or "(no terms matched)"

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        records = []
        for traj in eval_batch.trajectories or []:
            sc = traj["score"]
            if sc["closeness"] >= 1:
                continue
            ex = self.examples[traj["sid"]]
            rows = self.rows_for(traj["edits"])
            keys = "\n".join(f"- {k['key']}: expected {k['gold']}, produced {k.get('model')} ({_direction(k)})"
                             for k in sc["keys"][:12])
            block = (f"## Question\n{ex.question}\n\n## Counting code\n{ex.code[:2500]}\n\n"
                     f"## Result (closeness {sc['closeness']:.2f})\n{keys}\n\n## {term_tags(ex.question, rows)}\n\n"
                     f"## Terms in play (term: current class (mentions))\n{self._terms_in_play(ex, rows)}")
            records.append({"block": block})
        return {"dictionary_edits": records}

    def propose_new_texts(self, candidate, reflective_dataset, components_to_update):
        current = parse_edits(candidate.get("dictionary_edits", ""), self.terms, self.classes)
        blocks = [r["block"] for r in reflective_dataset.get("dictionary_edits", [])]
        if not blocks:
            return dict(candidate)
        try:
            with dspy.context(lm=self.reflection_lm, adapter=StaticFirstAdapter()):
                raw = self.propose(reference=self.reference, guidelines=self.guidelines,
                                   current_edits=format_edits(current), feedback="\n\n".join(blocks)).new_edits or ""
        except Exception as exc:  # noqa: BLE001 - a failed proposal keeps the current candidate
            raw = f"# proposal failed: {type(exc).__name__}"
        edits = dict(list(parse_edits(raw, self.terms, self.classes).items())[:MAX_EDITS])
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"raw": raw, "parsed": edits}) + "\n")
        return {"dictionary_edits": format_edits(edits)}


def prune(adapter: KnowledgeAdapter, edits: dict[str, str], rounds: int = 4) -> tuple[dict, dict]:
    """Keep only edits that help at least 2 training scenarios and hurt none, judged by
    removing each edit from the current set. Returns (kept edits, support per edit)."""
    kept, support = dict(edits), {}
    for _ in range(rounds):
        cur = adapter.scores(kept)
        support, drop = {}, []
        for key in list(kept):
            without = adapter.scores({k: v for k, v in kept.items() if k != key})
            helped = [s for s in cur if cur[s] > without[s] + 1e-6]
            hurt = [s for s in cur if cur[s] < without[s] - 1e-6]
            support[key] = helped
            if len(helped) < 2 or hurt:
                drop.append(key)
        if not drop:
            break
        for key in drop:
            kept.pop(key)
    return kept, {k: support.get(k, []) for k in kept}


def leave_one_out(adapter: KnowledgeAdapter, kept: dict, support: dict, need: int = 2) -> dict[str, float]:
    """Each scenario scored with only the edits that still help `need` other scenarios.
    need=2 mirrors the acceptance rule exactly (would the edit be kept without this
    scenario?), so an edit that helps exactly 2 scenarios counts for neither: a strict floor.
    need=1 is the lenient version."""
    out = {}
    for s in adapter.examples:
        edits = {k: v for k, v in kept.items() if len(set(support[k]) - {s}) >= need}
        out[s] = adapter.scores(edits, [s])[s]
    return out


def load_examples(run: str) -> tuple[list[Example], list[str]]:
    """Training scenarios from a step 1 run, with their saved counting code. Leaves out
    kind B, failed runs, and scenarios whose answer matched no answer key (a format problem
    that neither tags nor rules about counting can fix)."""
    src = out_dir() / run
    summary = {json.loads(l)["scenario_id"]: json.loads(l)
               for l in (src / "summary.jsonl").read_text(encoding="utf-8").splitlines()}
    examples, skipped = [], []
    for sid, row in summary.items():
        saved = json.loads((src / f"{sid}_r0.json").read_text(encoding="utf-8"))
        gold_keys = [k for k in row.get("keys", []) if k.get("gold") != "NOT_IN_GOLD"]
        no_key_matched = bool(gold_keys) and all(k.get("model") in (None, "MISSING") for k in gold_keys)
        if sid in KIND_B or not saved.get("code") or saved.get("aggregation_error") or no_key_matched:
            skipped.append(sid)
            continue
        examples.append(Example(sid, load_scenario(sid).question,
                                load_scenario(sid, with_answer=True).ground_truth, saved["code"]))
    return examples, skipped


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="step 1 training run folder with saved counting code")
    p.add_argument("--tag-model")
    p.add_argument("--dictionary-model")
    p.add_argument("--tags-file", help="use this cached tag file (overrides --tag-model and --dictionary-model)")
    p.add_argument("--reflection-model", required=True)
    p.add_argument("--max-metric-calls", type=int, default=400)
    p.add_argument("--minibatch", type=int, default=3)
    p.add_argument("--name", required=True)
    a = p.parse_args()

    run_dir = out_dir() / a.name
    run_dir.mkdir(parents=True, exist_ok=True)
    examples, skipped = load_examples(a.run)
    records = load_records(examples[0].sid)
    for ex in examples[1:]:  # all scenarios must share the notes, or the free check is wrong
        if load_records(ex.sid) != records:
            raise SystemExit(f"scenario {ex.sid} has different work orders")
    if a.tags_file:
        from harness.label_once import load_tags_file
        tags = load_tags_file(a.tags_file)
    else:
        tags = dictionary_tags(examples[0].sid, a.tag_model, a.dictionary_model)
    reflection_lm = make_lm(a.reflection_model, max_tokens=32000)
    adapter = KnowledgeAdapter(examples, records, tags, reflection_lm, run_dir / "proposals.jsonl")
    print(f"{len(examples)} training scenarios; skipped {skipped}", flush=True)

    base = adapter.scores({})
    print(f"no edits: {st.mean(base.values()):.3f}", flush=True)
    result = gepa.optimize(seed_candidate={"dictionary_edits": ""}, trainset=examples, valset=examples,
                           adapter=adapter, max_metric_calls=a.max_metric_calls,
                           reflection_minibatch_size=a.minibatch, run_dir=str(run_dir / "gepa"), seed=0)
    best = parse_edits(result.best_candidate["dictionary_edits"], adapter.terms, adapter.classes)
    best_scores = adapter.scores(best)
    kept, support = prune(adapter, best)
    kept_scores = adapter.scores(kept)
    loo = leave_one_out(adapter, kept, support, need=2)
    loo1 = leave_one_out(adapter, kept, support, need=1)

    spent = cost(a.reflection_model, reflection_lm.input_tokens, reflection_lm.output_tokens,
                 reflection_lm.cache_read_tokens, reflection_lm.cache_write_tokens)
    out = {
        "scenarios": [e.sid for e in examples], "skipped": skipped,
        "mean_no_edits": st.mean(base.values()), "mean_gepa_best": st.mean(best_scores.values()),
        "mean_kept": st.mean(kept_scores.values()), "mean_leave_one_out": st.mean(loo.values()),
        "mean_leave_one_out_lenient": st.mean(loo1.values()),
        "gepa_edits": len(best), "kept_edits": len(kept), "candidates": len(result.candidates),
        "per_scenario": {s: {"no_edits": base[s], "gepa": best_scores[s], "kept": kept_scores[s], "loo": loo[s],
                             "loo_lenient": loo1[s]} for s in base},
        "support": support, "reflection_calls": reflection_lm.calls, "reflection_cost": spent,
    }
    (run_dir / "result.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (run_dir / "dictionary_edits.txt").write_text(format_edits(kept) + "\n", encoding="utf-8")
    (run_dir / "gepa_best_edits.txt").write_text(format_edits(best) + "\n", encoding="utf-8")
    print(f"\ncandidates tried: {len(result.candidates)}; reflection calls {reflection_lm.calls}, cost {usd(spent)}")
    print(f"mean closeness on {len(examples)} training scenarios: no edits {out['mean_no_edits']:.3f}, "
          f"GEPA best ({len(best)} edits) {out['mean_gepa_best']:.3f}, kept after pruning ({len(kept)} edits) "
          f"{out['mean_kept']:.3f}, leave-one-out {out['mean_leave_one_out']:.3f} strict / "
          f"{out['mean_leave_one_out_lenient']:.3f} lenient")
    print(f"leave-one-out gain: {out['mean_leave_one_out'] - out['mean_no_edits']:+.3f} "
          f"({'worth testing on validation' if out['mean_leave_one_out'] - out['mean_no_edits'] >= 0.02 else 'under 0.02: stop'})")


if __name__ == "__main__":
    main()
