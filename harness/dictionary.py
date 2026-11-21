"""Term dictionary: classify each distinct tagged term once, and use that class everywhere.

Tagging note by note gives the same word different classes in different notes, which
throws counts off. The MaintIE experts classify a physical object by its inherent function
(the IEC 81346-2 basis of the scheme) and are mostly consistent per word. The dictionary
makes our tags consistent the same way, with no training answers:

1. Collect every distinct (kind, term) from the tags, with how the notes tagged it and up
   to two example notes.
2. Ask the model to classify every term by function, following the scheme and guidelines,
   VOTES times in shuffled batches, without showing how the notes tagged it. A class needs
   a strict majority of the votes.
3. Apply: every mention of the term (same kind) gets the dictionary class. Terms without a
   majority are left as tagged: their class depends on the note.

An entity's kind (object, activity, state, process, property) never changes, only its class
within that kind. The result is cached next to the tags.

    uv run python -m harness.dictionary --scenario 51 --tag-model anthropic/claude-sonnet-5 \
        --model anthropic/claude-sonnet-5
"""

from __future__ import annotations

import argparse
import collections
import copy
import functools
import hashlib
import json
import os
import random
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import dspy
from dspy.utils.exceptions import AdapterParseError

from common.adapter import StaticFirstAdapter
from common.cost import cost, usd
from common.lm import make_lm
from harness.program import load_guidelines, load_reference
from harness.records import load_records
from harness.tagging import KINDS, classify, object_classes, tag_all, tags_path

VOTES = 3
BATCH = 60
_LOCK = threading.Lock()


class ClassifyTerms(dspy.Signature):
    """Classify maintenance work-order terms exactly as the MaintIE expert annotators would,
    following the scheme (reference) and the annotation guidelines.

    Classify a physical object by its inherent function, as the scheme does (it follows
    IEC 81346-2): decide what the item does in the equipment, then pick the most specific
    class for that function, whatever the item is called. Classify activities, states,
    processes and properties by the guidelines' definitions.

    Each line gives a term, its kind, and example notes it appears in. Return one class path
    per term, of the same kind: an object stays a PhysicalObject class, a state stays a State
    class, and so on. If the class depends on the note, give the class that fits most uses."""

    reference: str = dspy.InputField(desc="MaintIE scheme: entity classes with definitions and examples.")
    guidelines: str = dspy.InputField(desc="MaintIE annotation guidelines the experts followed.")
    terms: str = dspy.InputField(desc="One per line: id | kind | term | example notes")
    term_classes: list[dict] = dspy.OutputField(
        desc='One object per term: {"id": <id>, "class": "<full class path, e.g. PhysicalObject / DrivingObject / '
             'CombustionEngine or State / UndesirableState / FailedState>"}')


def norm(text: str) -> str:
    """The form terms are matched on: lower case, single spaces, no surrounding punctuation."""
    return re.sub(r"\s+", " ", str(text).lower()).strip(" .,;:-'\"()")


def _display(kind: str, cls: str) -> str:
    return f"PhysicalObject / {cls}" if kind == "objects" and cls != "PhysicalObject" else cls


def collect_terms(records: list[dict], tags: dict) -> list[dict]:
    """Every distinct (kind, term), with its tag counts and up to two example notes."""
    text_of = {r["wonum"]: r["description"] or "" for r in records}
    seen: dict[tuple[str, str], dict] = {}
    for wonum, t in tags.items():
        for kind in KINDS:
            for ent in t.get(kind, []):
                term = norm(ent["text"])
                if not term:
                    continue
                e = seen.setdefault((kind, term), {"kind": kind, "term": term,
                                                   "classes": collections.Counter(), "examples": []})
                e["classes"][ent["class"]] += 1
                note = text_of.get(wonum, "")
                if len(e["examples"]) < 2 and note and note not in e["examples"]:
                    e["examples"].append(note)
    terms = sorted(seen.values(), key=lambda e: (e["kind"], e["term"]))
    for i, e in enumerate(terms):
        e["id"] = i
        e["classes"] = dict(e["classes"].most_common())
    return terms


def _line(e: dict) -> str:
    """What the model sees for one term. Deliberately blind to how the notes were tagged:
    shown the tagger's classes, the model copies them (a Haiku dry run kept the tagger's
    majority class for 808 of 815 terms), so the dictionary could never fix a class the
    tagger gets wrong every time. The tag counts stay in the saved entries for comparison."""
    examples = "; ".join(json.dumps(x, ensure_ascii=False) for x in e["examples"])
    return f"{e['id']} | {e['kind']} | {e['term']} | e.g. {examples}"


def parse_votes(items, batch: list[dict], classes: set[str]) -> dict[int, str]:
    """Model output -> {term id: class}, keeping only valid classes of the term's own kind."""
    by_id = {e["id"]: e for e in batch}
    votes: dict[int, str] = {}
    for item in items or []:
        try:
            e = by_id.get(int(item.get("id")))
        except (AttributeError, TypeError, ValueError):
            continue
        if e is None:
            continue
        kc = classify(item.get("class", ""), classes)
        if kc and kc[0] == e["kind"]:
            votes[e["id"]] = kc[1]
    return votes


def decide(votes: list[str], planned: int) -> str | None:
    """The class with a strict majority of the planned votes, else None (left as tagged)."""
    if not votes:
        return None
    top, n = collections.Counter(votes).most_common(1)[0]
    return top if 2 * n > planned else None


def _classify_batch(predict, lm, reference: str, guidelines: str, batch: list[dict], classes: set[str]) -> dict:
    lines = "\n".join(_line(e) for e in batch)
    items = []
    with dspy.context(lm=lm, adapter=StaticFirstAdapter()):
        for _ in range(2):  # one retry on an unparseable reply
            try:
                items = predict(reference=reference, guidelines=guidelines, terms=lines).term_classes or []
                break
            except (ValueError, AdapterParseError):
                continue
    return parse_votes(items, batch, classes)


def dictionary_path(scenario_id: str, tag_model: str, model: str, votes: int = VOTES):
    key = hashlib.sha1("\n".join([tags_path(scenario_id, tag_model).name, model, str(votes), str(BATCH),
                                  ClassifyTerms.__doc__]).encode("utf-8")).hexdigest()[:16]
    return tags_path(scenario_id, tag_model).with_name(f"dictionary_{key}.json")


def inconsistency(tags: dict) -> dict:
    """Label-free check: how many terms carry more than one class across notes."""
    by_term: dict[tuple[str, str], set] = collections.defaultdict(set)
    mentions: collections.Counter = collections.Counter()
    for t in tags.values():
        for kind in KINDS:
            for ent in t.get(kind, []):
                key = (kind, norm(ent["text"]))
                by_term[key].add(ent["class"])
                mentions[key] += 1
    multi = [k for k, v in by_term.items() if len(v) > 1]
    return {"terms": len(by_term), "terms_with_several_classes": len(multi),
            "mentions_of_those_terms": sum(mentions[k] for k in multi)}


def apply_dictionary(tags: dict, dictionary: dict) -> tuple[dict, int]:
    """Copy of the tags with every dictionary term set to its class. Returns (tags, mentions changed)."""
    entries = dictionary["entries"]
    new = copy.deepcopy(tags)
    changed = 0
    for t in new.values():
        cls_by_i = {}
        for kind in KINDS:
            for ent in t.get(kind, []):
                e = entries.get(f"{kind}|{norm(ent['text'])}")
                if e and e["class"] and e["class"] != ent["class"]:
                    ent["class"] = e["class"]
                    changed += 1
                if "i" in ent:  # tags from before relations existed have no entity index
                    cls_by_i[ent["i"]] = ent["class"]
        for rel in t.get("relations", []):
            for end in ("head", "tail"):
                if rel[end].get("i") in cls_by_i:
                    rel[end]["class"] = cls_by_i[rel[end]["i"]]
    return new, changed


_EDIT = re.compile(r"^\s*(objects|activities|states|processes|properties)\s*\|\s*(.+?)\s*->\s*(.+?)\s*$")


def known_terms(tags: dict) -> set[tuple[str, str]]:
    return {(kind, norm(ent["text"])) for t in tags.values() for kind in KINDS for ent in t.get(kind, [])}


def parse_edits(text: str, terms: set[tuple[str, str]], classes: set[str]) -> dict[str, str]:
    """Learned edits, one per line: '<kind> | <term> -> <class path>  # reason'.
    Returns {'kind|term': class}. Drops lines whose term is not in the notes, whose class is
    not a MaintIE class, or whose class is of another kind."""
    edits: dict[str, str] = {}
    for line in (text or "").splitlines():
        m = _EDIT.match(line.split("#", 1)[0])
        if not m:
            continue
        kind, term = m.group(1), norm(m.group(2))
        kc = classify(m.group(3), classes)
        if (kind, term) in terms and kc and kc[0] == kind:
            edits[f"{kind}|{term}"] = kc[1]
    return edits


def format_edits(edits: dict[str, str]) -> str:
    lines = []
    for key, cls in sorted(edits.items()):
        kind, term = key.split("|", 1)
        lines.append(f"{kind} | {term} -> {_display(kind, cls)}")
    return "\n".join(lines)


def apply_edits(tags: dict, edits: dict[str, str]) -> tuple[dict, int]:
    """Copy of the tags with the learned edits applied (on top of any dictionary)."""
    return apply_dictionary(tags, {"entries": {k: {"class": c} for k, c in edits.items()}})


_SCHEME_ROW = re.compile(r"^\| ([A-Za-z][A-Za-z /]*?) \|[^|\n]*\| ([^|\n]*?) \|\s*$", re.M)


def scheme_examples(reference: str, classes: set[str]) -> dict[tuple[str, str], str]:
    """(kind, term) -> class for every example term that the public MaintIE scheme lists
    under exactly one class: the experts' conventions in writing (e.g. "oil" is a
    WearProtectingObject). Terms listed under several classes are left out."""
    seen: dict[tuple[str, str], set] = collections.defaultdict(set)
    for path, examples in _SCHEME_ROW.findall(reference):
        kc = classify(path, classes)
        if not kc:
            continue
        for ex in examples.split(","):
            term = norm(ex)
            if term and set(term) != {"-"}:
                seen[(kc[0], term)].add(kc[1])
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def scheme_edits(tags: dict, reference: str, classes: set[str]) -> dict[str, str]:
    """Edits that give every tagged term the scheme lists as an example its scheme class."""
    terms = known_terms(tags)
    return {f"{kind}|{term}": cls for (kind, term), cls in scheme_examples(reference, classes).items()
            if (kind, term) in terms}


def _write_json(path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def build_dictionary(scenario_id: str, tag_model: str, model: str, votes: int = VOTES, threads: int = 4) -> dict:
    """Build (or load) the dictionary for these tags. Saves after each voting pass, so a
    stopped run resumes."""
    path = dictionary_path(scenario_id, tag_model, model, votes)
    if path.exists():
        return _load(str(path))
    partial = path.with_name(path.stem + ".partial.json")
    done = json.loads(partial.read_text(encoding="utf-8")) if partial.exists() else {}

    records, tags = load_records(scenario_id), tag_all(scenario_id, tag_model)
    reference, guidelines = load_reference(), load_guidelines()
    classes = object_classes(reference)
    terms = collect_terms(records, tags)
    lm = make_lm(model, max_tokens=32000)
    predict = dspy.Predict(ClassifyTerms)
    all_votes: dict[str, list[str]] = done.get("votes", {})
    spent = done.get("spent", {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                               "cache_read_tokens": 0, "cache_write_tokens": 0})

    def usage() -> dict:
        return {"calls": spent["calls"] + lm.calls, "input_tokens": spent["input_tokens"] + lm.input_tokens,
                "output_tokens": spent["output_tokens"] + lm.output_tokens,
                "cache_read_tokens": spent["cache_read_tokens"] + lm.cache_read_tokens,
                "cache_write_tokens": spent["cache_write_tokens"] + lm.cache_write_tokens}

    for v in range(done.get("passes", 0), votes):
        order = terms[:]
        random.Random(v).shuffle(order)
        batches = [order[i:i + BATCH] for i in range(0, len(order), BATCH)]
        with ThreadPoolExecutor(max_workers=threads) as pool:
            results = list(pool.map(lambda b: _classify_batch(predict, lm, reference, guidelines, b, classes), batches))
        for result in results:
            for i, c in result.items():
                all_votes.setdefault(str(i), []).append(c)
        _write_json(partial, {"passes": v + 1, "votes": all_votes, "spent": usage()})
        print(f"vote {v + 1}/{votes}: {sum(len(r) for r in results)}/{len(terms)} terms classified", flush=True)

    entries = {}
    for e in terms:
        vs = all_votes.get(str(e["id"]), [])
        entries[f"{e['kind']}|{e['term']}"] = {"kind": e["kind"], "term": e["term"], "class": decide(vs, votes),
                                               "votes": vs, "tagged": e["classes"],
                                               "count": sum(e["classes"].values())}
    result = {"tag_model": tag_model, "model": model, "votes": votes, "spent": usage(), "entries": entries}
    applied, changed = apply_dictionary(tags, result)
    decided = sum(1 for x in entries.values() if x["class"])
    result["stats"] = {"terms": len(entries), "decided": decided, "left_as_tagged": len(entries) - decided,
                       "mentions_changed": changed, "before": inconsistency(tags), "after": inconsistency(applied)}
    _write_json(path, result)
    partial.unlink(missing_ok=True)
    return result


@functools.lru_cache(maxsize=8)
def _load(path: str) -> dict:
    with _LOCK:
        return json.loads(open(path, encoding="utf-8").read())


def dictionary_tags(scenario_id: str, tag_model: str, model: str) -> dict:
    """The scenario's tags with the dictionary applied (builds the dictionary if needed)."""
    tags = tag_all(scenario_id, tag_model)
    applied, _ = apply_dictionary(tags, build_dictionary(scenario_id, tag_model, model))
    return applied


def main() -> None:
    import common.paths  # noqa: F401 - loads .env

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", required=True, help="any scenario over the notes to classify")
    p.add_argument("--tag-model", required=True, help="model whose tags to use")
    p.add_argument("--model", required=True, help="model that classifies the terms")
    p.add_argument("--votes", type=int, default=VOTES)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    d = build_dictionary(a.scenario, a.tag_model, a.model, votes=a.votes, threads=a.threads)
    s, u = d["stats"], d["spent"]
    print(f"{s['terms']} terms; {s['decided']} decided, {s['left_as_tagged']} left as tagged; "
          f"{s['mentions_changed']} mentions changed")
    print(f"terms with more than one class: {s['before']['terms_with_several_classes']} before, "
          f"{s['after']['terms_with_several_classes']} after")
    print(f"{u['calls']} calls, {u['input_tokens']} in ({u['cache_read_tokens']} cached) / {u['output_tokens']} out; "
          f"cost {usd(cost(a.model, u['input_tokens'], u['output_tokens'], u['cache_read_tokens'], u['cache_write_tokens']))}")


if __name__ == "__main__":
    main()
