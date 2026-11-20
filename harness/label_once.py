"""Label-once harness: notes are tagged once (harness/tagging.py); per question, the model
writes counting code over the tagged rows, and code produces the answer.

Self-checks, all without the answer key:
- term report (no model): how the tags treat each word of the question, so conflicts such
  as "the question calls X wear, but X is tagged as a failed state" are visible up front;
- format check (no model): integer asked but not given, or keys the question does not list;
- optional exploration before writing the code (--explore-rounds);
- optional review-and-repair after the first answer (--review-rounds): the model writes a
  check snippet, sees its output, then corrects clearly wrong tags on specific notes and/or
  rewrites the code; the count is rerun.

GEPA can optimize the instructions of every predictor; the tags are fixed inputs.
"""

from __future__ import annotations

import ast
import collections
import functools
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation

import dspy
from dspy.utils.exceptions import AdapterParseError

from common.adapter import StaticFirstAdapter
from harness.aggregate import (HELPER_NAMES, AggregationError, answer_text, check_code, clean_code, run_code,
                               run_explore, salvage_code)
from harness.evidence import POLICIES, assess_checks
from harness.program import RAW_FIELDS, load_guidelines, load_reference
from harness.records import load_records
from harness.tagging import KINDS, object_classes, parse_note, tag_all

N_SAMPLES = 20
N_EXACT_SAMPLES = 10
MAX_TERMS = 40
MAX_CORRECTIONS = 60
_KIND_NAME = {"objects": "object", "activities": "activity", "states": "state", "processes": "process",
              "properties": "property"}
_STOP = set("""a an the and or of to in on for with from by as at is are be been was were it its that this these
those only one any all each not no nor but if then than into per also such other how many much what which who
whose when where count counts counting counted return returns returned number numbers integer single final output
nothing else text additional explanation markdown sentence extra please review check include including exclude
excluding treat treated mention mentions mentioned record records workorder workorders work order orders job jobs
description descriptions team using use used clearly stated json object list python style tuples tuple sorted
highest lowest pairs keys key part cases case data value values exact exactly category categories result results
answer format your you they them their there here should would could will must may can do does did done
""".split())


class WriteCountingCode(dspy.Signature):
    """You answer a counting question about maintenance work orders. Every work order has
    already been tagged, following the reference (the MaintIE scheme) and the annotation
    guidelines the expert annotators used: its physical objects and their classes,
    activities, states, processes and properties, and the relations between them (which
    object a state, process or activity applies to, part-of, contains, ...). The answer key
    was computed from tags like these, not from keyword matching on the question's wording.
    Map the question onto the tag classes and relations: decide which tags select the
    records to count and which exclude them. Check the term report: where the question puts
    one of its own words in a different category than the tags do, follow the tags and the
    reference, and treat the question's words as hints. Use the note text only when no tag
    captures what the question asks. Write aggregate(rows) that returns {'answer': <answer
    in exactly the format the question asks for>, 'counted_ids': [<id of every row that
    contributed>]}. Do all counting, grouping, sorting, percentages and rounding in the code."""

    question: str = dspy.InputField()
    reference: str = dspy.InputField(desc="MaintIE scheme: class definitions and examples.")
    guidelines: str = dspy.InputField(desc="MaintIE annotation guidelines the tags follow.")
    data_description: str = dspy.InputField(desc="Row format, tag vocabulary with counts, and sample rows.")
    term_tags: str = dspy.InputField(desc="How the tags treat each word of the question.")
    previous_error: str = dspy.InputField(desc="Error from the last attempt, or empty.")
    aggregation_code: str = dspy.OutputField(
        desc="Python source defining aggregate(rows). Standard library only: json, math, collections, re, "
             "statistics, itertools.")


class ExploreData(dspy.Signature):
    """Before the final counting code is written, look at the tagged data. Write a short
    Python snippet that prints what you need to check: which tag classes and span texts
    match the question's concepts, notes that mention them but are tagged differently or
    not at all, and counts under the different readings of the question that would change
    the answer. `rows` is predefined (the list of row dicts). Print compactly: totals and
    small samples, never whole rows lists. Standard library only. If the findings so far are
    enough to write the final code, return an empty snippet."""

    question: str = dspy.InputField()
    reference: str = dspy.InputField(desc="MaintIE scheme: class definitions and examples.")
    data_description: str = dspy.InputField(desc="Row format, tag vocabulary with counts, and sample rows.")
    findings: str = dspy.InputField(desc="Earlier snippets and what they printed.")
    exploration_code: str = dspy.OutputField(desc="Python snippet that prints findings, or empty if done.")


ExploreDataWithEvidence = ExploreData.with_instructions(
    ExploreData.instructions + """

    This is the first exploration round. List up to eight concrete evidence checks
    that cover the question's filters, grouping and relationships. The runtime
    independently checks them against the rows. Use these exact JSON shapes:
    {"kind":"raw","field":"status","value":"COMP"} for a raw field filter;
    {"kind":"tag","field":"states","value":"FailedState"} for a tag class;
    {"kind":"relation","type":"hasPatient","head":"FailedState","tail":"Pump"}
    for a directed relation with exact endpoint class names;
    {"kind":"group","field":"location"} for grouping by a raw field.
    Use actual field and class names from the data description. Report separate
    conditions separately. Return an empty checks list when you cannot express
    the question's requirements with these checks. Print the observations that
    the counting writer should see. The checks complement the executed snippet."""
).append("evidence_checks", dspy.OutputField(desc="JSON list of evidence checks."), type_=list[dict])


WriteCountingCodeAfterExplore = WriteCountingCode.append(
    "findings", dspy.InputField(desc="What your exploration snippets printed about the data."))


class CheckAnswer(dspy.Signature):
    """Your counting code produced an answer. Before it is final, check it for mistakes.
    Write a short Python snippet that prints evidence for the usual failure types:
    (1) tagging mistakes: notes whose text clearly expresses what the question asks about
    but were not counted (their tags miss it or use another class), and counted notes whose
    text does not really express it; (2) interpretation: whether the selection is too broad
    or too narrow for the question, e.g. counts under the other plausible readings;
    (3) format: whether the answer has exactly the form the question asks for.
    `rows` (the row dicts) and `counted` (the ids your code counted) are predefined. Print
    compactly: totals, and samples of at most 15 notes each with id, text and relevant tags.
    Standard library only."""

    question: str = dspy.InputField()
    data_description: str = dspy.InputField(desc="Row format, tag vocabulary with counts, and sample rows.")
    term_tags: str = dspy.InputField(desc="How the tags treat each word of the question.")
    code: str = dspy.InputField(desc="The counting code that produced the answer.")
    answer_summary: str = dspy.InputField(desc="The answer, how many rows were counted, and format-check results.")
    check_code: str = dspy.OutputField(desc="Python snippet that prints the evidence.")


class ReviseAnswer(dspy.Signature):
    """Decide whether your answer needs fixing, using the check output. Two kinds of fix are
    allowed: (a) tag corrections for specific notes you saw in the check output whose tags
    clearly contradict the reference and guidelines (give the note id and its full corrected
    annotation); (b) revised counting code when the selection, the interpretation or the
    format was wrong. Correct only clear annotation errors; never change tags to force an
    answer you expect. If nothing needs fixing, return an empty list and empty code."""

    question: str = dspy.InputField()
    reference: str = dspy.InputField(desc="MaintIE scheme: class definitions and examples.")
    guidelines: str = dspy.InputField(desc="MaintIE annotation guidelines the tags follow.")
    data_description: str = dspy.InputField(desc="Row format, tag vocabulary with counts, and sample rows.")
    term_tags: str = dspy.InputField(desc="How the tags treat each word of the question.")
    code: str = dspy.InputField(desc="The counting code that produced the answer.")
    answer_summary: str = dspy.InputField(desc="The answer, how many rows were counted, and format-check results.")
    check_output: str = dspy.InputField(desc="Your check snippet and what it printed.")
    tag_corrections: list[dict] = dspy.OutputField(
        desc='Full replacement annotation per corrected note: [{"id": <row id>, "entities": [[text, class path]], '
             '"relations": [[head index, relation, tail index]]}], or [] if no tag needs correcting.')
    revised_code: str = dspy.OutputField(desc="Complete Python source defining aggregate(rows), or empty if the "
                                              "current code is right.")


# ── Building the rows and what the model sees ──


@functools.lru_cache(maxsize=4)
def _tags_file(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def load_tags_file(path: str) -> dict:
    """{wonum: tags} from a cached tag file (harness/tagging.py output)."""
    data = json.loads(_tags_file(str(path)))
    if not isinstance(data, dict) or not isinstance(data.get("tags"), dict):
        raise ValueError("tag cache must contain a tags object")
    if "spent" in data and "untagged" not in data:
        raise ValueError("partial tagging checkpoint supplied instead of a final tag cache")
    return data["tags"]


def check_tags_file(path: str) -> None:
    """Read the current file at startup; rollouts reuse these checked bytes."""
    _tags_file.cache_clear()
    tags = load_tags_file(path)

    def valid_entity(entity, *, indexed):
        return (isinstance(entity, dict) and isinstance(entity.get("text"), str)
                and isinstance(entity.get("class"), str)
                and ((type(entity.get("i")) is int and entity["i"] >= 0) if indexed else "i" not in entity))

    for row in tags.values():
        if not isinstance(row, dict):
            raise ValueError("invalid tag row")
        # Caches from before relation tagging have neither relations nor entity indices.
        indexed = "relations" in row
        for kind in KINDS:
            if not isinstance(row.get(kind), list):
                raise ValueError(f"tag row must contain a list for {kind}")
            if not all(valid_entity(entity, indexed=indexed) for entity in row[kind]):
                raise ValueError(f"invalid entity in {kind}")
        relations = row.get("relations", [])
        if not isinstance(relations, list):
            raise ValueError("tag row relations must be a list")
        for rel in relations:
            if not isinstance(rel, dict) or not isinstance(rel.get("type"), str):
                raise ValueError("invalid relation")
            for end in ("head", "tail"):
                entity = rel.get(end)
                if not valid_entity(entity, indexed=True) or entity.get("kind") not in KINDS:
                    raise ValueError(f"invalid relation {end}")


def build_rows(records: list[dict], tags: dict) -> list[dict]:
    rows = []
    for r in records:
        t = tags.get(r["wonum"]) or {k: [] for k in KINDS}
        rows.append({"id": r["wonum"], "text": r["description"], **{k: r.get(k) for k in RAW_FIELDS},
                     **{k: t.get(k, []) for k in KINDS}, "relations": t.get("relations", []),
                     "tagged": r["wonum"] in tags})
    return rows


def _rel_text(rel: dict) -> str:
    return f"{rel['head']['text']} -{rel['type']}-> {rel['tail']['text']}"


def describe(rows: list[dict], exact: bool = False) -> str:
    """Row format, tag vocabulary and sample rows. exact=True (small models, --exact-samples) shows
    the sample rows exactly as aggregate(rows) receives them, instead of the compact form."""
    counts = {k: collections.Counter(p["class"] for r in rows for p in r[k]) for k in KINDS}
    rel_counts = collections.Counter(
        f"{rel['type']}: {rel['head']['kind']} -> {rel['tail']['kind']}" for r in rows for rel in r["relations"])
    lines = [
        f"There are {len(rows)} rows, one per work order. Each row is a dict:",
        "- id: work-order number (unique); text: the technician's short note",
        "- assetnum (string or null), location, status, worktype (strings), wopriority (int)",
        "- objects, activities, states, processes, properties: lists of {'text': span, 'class': class, 'i': index}",
        "  (object classes are PhysicalObject paths without the leading 'PhysicalObject / '; 'PhysicalObject'",
        "  alone means a generic object; nested entities appear separately, e.g. 'centrifugal pump' and 'pump')",
        "- relations: list of {'type': relation, 'head': entity, 'tail': entity}, where each entity is",
        "  {'i', 'kind', 'text', 'class'} and kind is one of objects/activities/states/processes/properties.",
        "  Types: hasPatient (activity/state/process -> the object it affects), hasAgent, hasPart (whole -> part),",
        "  contains (container -> contents), hasProperty (object -> property), isA (specific -> general)",
        "- tagged: False if tagging failed for this row (its tag lists are empty)",
        "",
        "Tag vocabulary (class: number of tags):",
    ]
    for k in KINDS:
        lines.append(f"{k}: " + ", ".join(f"{c} ({n})" for c, n in counts[k].most_common()))
    lines.append("relations: " + ", ".join(f"{c} ({n})" for c, n in rel_counts.most_common()))
    if exact:
        tagged = [r for r in rows if r["relations"]]
        step = max(1, len(tagged) // N_EXACT_SAMPLES)
        lines += ["", "Sample rows, exactly as aggregate(rows) receives them (every row has these keys):"]
        lines += [json.dumps(r) for r in tagged[::step][:N_EXACT_SAMPLES]]
        return "\n".join(lines)
    step = max(1, len(rows) // N_SAMPLES)
    lines += ["", "Sample rows:"]
    for r in rows[::step][:N_SAMPLES]:
        lines.append(json.dumps({"text": r["text"], **{k: [[p["text"], p["class"]] for p in r[k]] for k in KINDS},
                                 "relations": [_rel_text(rel) for rel in r["relations"]]}))
    return "\n".join(lines)


def term_tags(question: str, rows: list[dict], max_terms: int = MAX_TERMS) -> str:
    """For each word of the question that occurs in the notes: how many notes contain it,
    and which tag classes the spans containing it received. Words match as prefixes
    ("leak" also matches "leaking")."""
    terms = list(dict.fromkeys(w for w in re.findall(r"[a-z][a-z\-]{2,}", question.lower()) if w not in _STOP))
    texts = [(r["text"] or "").lower() for r in rows]
    lines = ["How the tags treat the question's own words (notes containing the word; classes of tag spans "
             "containing it). Where the question puts a word in a different category than its tags, the tags "
             "follow the reference."]
    for term in terms:
        pat = re.compile(r"\b" + re.escape(term))
        n_text = sum(1 for t in texts if pat.search(t))
        if not n_text:
            continue
        classes = collections.Counter(f"{_KIND_NAME[k]} {p['class']}" for r in rows for k in KINDS
                                      for p in r[k] if pat.search((p["text"] or "").lower()))
        tagged = ", ".join(f"{c} ({n})" for c, n in classes.most_common(4)) or "not part of any tag"
        lines.append(f"- '{term}': in {n_text} notes; tagged as {tagged}")
        if len(lines) > max_terms:
            break
    return "\n".join(lines)


# ── Format check (no model) ──

_INT_ASK = re.compile(r"\b(single|one|an|a)\s+integer\b|\bsingle number\b", re.I)
_QUOTED = re.compile(r"[\"“]([^\"”\n]{2,60})[\"”]")


def _norm_label(s) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def _parse_answer(answer):
    if not isinstance(answer, str):
        return answer
    for parse in (json.loads, ast.literal_eval):
        try:
            return parse(answer)
        except (ValueError, SyntaxError, TypeError, RecursionError):
            continue
    return answer


def format_issues(question: str, answer) -> list[str]:
    """Problems with the answer's form that need no answer key to see."""
    value = _parse_answer(answer)
    issues = []
    if value in ("", None, [], {}):
        issues.append("The answer is empty.")
    if _INT_ASK.search(question) and not (isinstance(value, int) and not isinstance(value, bool)
                                          or isinstance(value, float) and value.is_integer()):
        issues.append("The question asks for a single number, but the answer is not one.")
    labels = {_norm_label(q) for q in _QUOTED.findall(question) if re.search(r"[A-Za-z]", q)}
    if len(labels) >= 2:
        if isinstance(value, dict):
            keys = list(value)
        elif isinstance(value, list):
            keys = [v[0] for v in value if isinstance(v, (list, tuple)) and v and isinstance(v[0], str)]
        else:
            keys = []
        unknown = [k for k in keys if _norm_label(k) not in labels]
        if unknown:
            issues.append(f"These answer keys are not among the labels the question lists: {unknown}")
        exact = {q.strip() for q in _QUOTED.findall(question)}
        by_norm = {_norm_label(q): q.strip() for q in exact}
        miscased = [k for k in keys if isinstance(k, str) and k.strip() not in exact and _norm_label(k) in by_norm]
        if miscased:
            issues.append(f"Use the key names {EXACT_KEYS} {[by_norm[_norm_label(k)] for k in miscased]} "
                          f"(the answer has {miscased}).")
    return issues


EXACT_KEYS = "exactly as the question writes them:"
FIXABLE = ("single number", EXACT_KEYS)  # format issues worth one more try

_TAG_KEYS = {"class", "relations"}
HELPERS_DOC = """

Helper functions, already defined in your code's scope (no import). Use them instead of comparing class
strings yourself: they accept a class in any case or spacing, include subclasses (under=True), and raise an
error naming the closest valid classes when a class, kind or relation type does not exist in the data.
- find_entities(row, kind, cls=None, under=True) -> list of the row's entity dicts of that kind ('objects',
  'activities', 'states', 'processes' or 'properties'); only those of class cls if cls is given, e.g.
  find_entities(r, 'activities', 'Replace'), find_entities(r, 'objects', 'DrivingObject'),
  find_entities(r, 'states', 'UndesirableState') (also matches DegradedState and FailedState).
- has_entity(row, kind, cls=None, under=True) -> True if find_entities(...) is not empty.
- find_relations(row, type=None, head_kind=None, head_class=None, tail_kind=None, tail_class=None,
  under=True) -> list of the row's relation dicts ({'type', 'head', 'tail'}) matching every given filter, e.g.
  find_relations(r, 'hasPatient', head_kind='activities', head_class='Replace', tail_kind='objects').
- entity_classes(row, kind) -> set of the class strings of the row's entities of that kind.
Example:
def aggregate(rows):
    ids = [r['id'] for r in rows if find_relations(r, 'hasPatient', head_kind='states', head_class='FailedState',
                                                   tail_kind='objects', tail_class='GeneratingObject')]
    return {'answer': len(ids), 'counted_ids': ids}
"""
IGNORES_TAGS = ("Your code never reads the tags: it selects records only by matching words in the note text. "
                "The answer key was computed from the tags, so select the records by tag classes and relations, "
                "and use the question's words and the term report only to decide which classes are meant. Use "
                "the note text only for a concept that no tag class captures.")


SHORT_CODE = ("\n\n## Code style\nWrite one short aggregate(rows) function, under 60 lines, without comments and "
              "without alternative versions. Return {'answer': ..., 'counted_ids': [...]}.")


def _all_zero(value) -> bool:
    if isinstance(value, dict):
        return bool(value) and all(_all_zero(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return bool(value) and all(_all_zero(v) for v in value)
    if isinstance(value, str):
        try:
            return Decimal(value).is_zero()
        except InvalidOperation:
            return False
    return type(value) in (int, float, Decimal) and value == 0


def counted_nothing(result: dict) -> bool:
    """Require complete empty row evidence and a zero count or explicitly empty collection."""
    if not result.get("counted_ids_complete", True) or result.get("counted_ids") != []:
        return False
    value = result.get("answer")
    try:
        if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
            value = json.loads(value, parse_float=Decimal)
        return value == [] or value == {} or _all_zero(value)
    except (ValueError, InvalidOperation, RecursionError):
        return False


def object_prefix_repair(code: str, rows: list[dict], original_answer, *, helpers: bool = False):
    """Try one literal-only repair on a direct object-tag comparison."""
    classes = {obj["class"] for row in rows for obj in row["objects"]}
    tree = ast.parse(clean_code(code))
    for gen in ast.walk(tree):
        if not isinstance(gen, (ast.GeneratorExp, ast.ListComp)) or len(gen.generators) != 1:
            continue
        loop = gen.generators[0]
        match loop:
            case ast.comprehension(target=ast.Name(id=name), iter=ast.Subscript(
                    value=ast.Name(), slice=ast.Constant(value="objects"))):
                pass
            case _:
                continue
        for expr in (gen.elt, *loop.ifs):
            match expr:
                case ast.Compare(left=left, ops=[ast.Eq()], comparators=[right]):
                    pass
                case _:
                    continue
            for access, literal in ((left, right), (right, left)):
                match access:
                    case ast.Subscript(value=ast.Name(id=var), slice=ast.Constant(value="class")):
                        pass
                    case ast.Call(func=ast.Attribute(value=ast.Name(id=var), attr="get"),
                                  args=[ast.Constant(value="class"), *_]):
                        pass
                    case _:
                        continue
                if var != name or not isinstance(literal, ast.Constant) or not isinstance(literal.value, str):
                    continue
                raw = literal.value
                canonical = raw.removeprefix("PhysicalObject / ")
                if raw == canonical or canonical not in classes or raw in classes:
                    continue
                literal.value = canonical
                try:
                    expected = run_code(ast.unparse(tree), rows, helpers=helpers)
                except AggregationError:
                    return None
                if not expected["counted_ids"] or json.dumps(expected["answer"], sort_keys=True) == json.dumps(original_answer, sort_keys=True):
                    return None
                return raw, canonical, expected
    return None


def _letters(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def literal_mismatches(code: str, rows: list[dict], limit: int = 12) -> list[str]:
    """Small models (--literal-check): string literals in the code that look like a class, relation
    type or field of the data but are not written the way the data writes them (case, spaces,
    slashes, prefixes), each with the exact form, plus relations parsed as text. Label-free."""
    try:
        tree = ast.parse(clean_code(code))
    except SyntaxError:
        return []
    classes = {e["class"] for r in rows for k in KINDS for e in r[k]}
    rtypes = {rel["type"] for r in rows for rel in r["relations"]}
    exact = classes | rtypes | set(rows[0] if rows else ()) | {"text", "class", "i", "type", "head", "tail", "kind"}
    by_letters: dict[str, set[str]] = collections.defaultdict(set)
    for c in classes:
        by_letters[_letters(c)].add(c)
        by_letters[_letters(c.split(" / ")[-1])].add(c.split(" / ")[-1] if c.count(" / ") else c)
    for t in rtypes:
        by_letters[_letters(t)].add(t)
    out = []
    literals = sorted({n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)})
    for lit in literals:
        key = _letters(lit)
        if not key or lit in exact or any(lit in c for c in classes | rtypes):
            continue
        parts = [p for p in re.split(r"\s*/\s*", lit.strip("/ ")) if p]
        hits = (by_letters.get(key) or by_letters.get(_without_object_prefix(key))
                or (by_letters.get(_letters(parts[-1])) if len(parts) > 1 else None))
        if hits:
            out.append(f"{lit!r} is not written as in the data; it is {' or '.join(repr(h) for h in sorted(hits)[:2])}")
    if "->" in code and "relations" in code:
        out.append("relations are dicts {'type', 'head', 'tail'} (head and tail are entity dicts), not text: "
                   "do not parse them as strings")
    return out[:limit]


def rewrite_literals(code: str, rows: list[dict], broad: bool = False) -> str | None:
    """Small models: the code with every string literal that matches exactly one class or relation
    type of the data, once case, spaces and slashes are ignored, replaced by that exact string; None
    if nothing would change. By default only strings that are compared with something are changed;
    broad=True changes every string except dict keys, subscripts and .get() keys (usually the
    answer's own keys). Use it only when the code counted nothing, and keep it only if it then
    counts something."""
    try:
        tree = ast.parse(clean_code(code))
    except SyntaxError:
        return None
    classes = {e["class"] for r in rows for k in KINDS for e in r[k]}
    rtypes = {rel["type"] for r in rows for rel in r["relations"]}
    targets: dict[str, set[str]] = collections.defaultdict(set)
    for s in classes | rtypes:
        targets[_letters(s)].add(s)
    for c in classes:  # a leaf alone ('WearProtectingObject') is fine with `in`; map only its miswritten forms
        leaf = c.split(" / ")[-1]
        targets[_letters(leaf)].add(leaf)
    def strings(node):  # string constants of an operand, including inside a list, set or tuple
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node]
        if isinstance(node, (ast.List, ast.Set, ast.Tuple)):
            return [e for e in node.elts if isinstance(e, ast.Constant) and isinstance(e.value, str)]
        return []

    if broad:  # every string except dict keys, subscripts and .get()/.setdefault() keys (usually the answer's keys)
        skip = {id(k) for n in ast.walk(tree) if isinstance(n, ast.Dict) for k in n.keys if k is not None}
        skip |= {id(n.slice) for n in ast.walk(tree) if isinstance(n, ast.Subscript)}
        skip |= {id(a) for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr in ("get", "setdefault", "pop") for a in n.args[:1]}
        nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                 and id(n) not in skip]
    else:  # only strings that are compared with something: ==, !=, in, and startswith/endswith/find
        nodes = []
        for n in ast.walk(tree):
            if isinstance(n, ast.Compare):
                for operand in [n.left, *n.comparators]:
                    nodes += strings(operand)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and \
                    n.func.attr in ("startswith", "endswith", "find", "index", "count"):
                for a in n.args:
                    nodes += strings(a)
    changed = False
    for node in nodes:
        lit = node.value
        hits = targets.get(_letters(lit)) or targets.get(_without_object_prefix(_letters(lit)))
        if hits and len(hits) == 1 and lit not in hits:
            node.value = next(iter(hits))
            changed = True
    return ast.unparse(tree) if changed else None


def literal_hint(code: str, rows: list[dict]) -> str:
    found = literal_mismatches(code, rows)
    if not found:
        return ""
    return (" Strings in your code that do not match the data exactly (comparisons are case- and space-sensitive; "
            "keep the answer's own keys as the question asks): " + "; ".join(found) + ".")


def uses_tags(code: str) -> bool:
    """True if the counting code reads a tag class or the relations, not only the note text."""
    try:
        tree = ast.parse(clean_code(code))
    except SyntaxError:
        return True  # broken code is left to the other checks
    return any((isinstance(n, ast.Constant) and n.value in _TAG_KEYS)
               or (isinstance(n, ast.Name) and n.id in HELPER_NAMES) for n in ast.walk(tree))


def answer_summary(result: dict, issues: list[str]) -> str:
    count = len(result["counted_ids"]) if result.get("counted_ids_complete", True) else "unknown"
    return (f"Answer: {answer_text(result['answer'])}\nRows counted: {count}\n"
            f"Format check: {'; '.join(issues) if issues else 'ok'}")


def _without_object_prefix(key: str) -> str:
    """A letters-only key without a leading 'PhysicalObject' (object classes are stored without it)."""
    return key[len("physicalobject"):] if key.startswith("physicalobject") and key != "physicalobject" else key


# ── Repairs ──


def apply_corrections(rows: list[dict], corrections, classes: set[str],
                      max_n: int = MAX_CORRECTIONS) -> tuple[list[dict], list[str]]:
    """Replace the tags of the corrected notes (validated like the tagger's output)."""
    index = {r["id"]: i for i, r in enumerate(rows)}
    new_rows, applied = list(rows), []
    for item in (corrections or [])[:max_n]:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("id", "")).strip()
        if rid not in index or rid in applied:
            continue
        tags = parse_note(item, classes, lenient=True)
        if tags is None:
            continue
        i = index[rid]
        new_rows[i] = {**rows[i], **{k: tags[k] for k in KINDS}, "relations": tags["relations"],
                       "tagged": True, "corrected": True}
        applied.append(rid)
    return new_rows, applied


class LabelOnceProgram(dspy.Module):
    def __init__(self, tag_model: str, explore_rounds: int = 0, review_rounds: int = 0,
                 dictionary_model: str | None = None, dictionary_edits: str | None = None,
                 counting_rules: str | None = None, tags_file: str | None = None, scheme_examples: bool = False,
                 code_guidelines: bool = True, term_report: bool = True, tag_check: bool = False,
                 robust_code: bool = False, worked_examples: int = 0, examples_run: str | None = None,
                 exact_samples: bool = False, literal_check: bool = False, helpers: bool = False,
                 rewrite_zero_once: bool = False, exploration_policy: str | None = None):
        super().__init__()
        if exploration_policy is not None:
            if exploration_policy not in POLICIES or explore_rounds:
                raise ValueError("choose an evidence experiment policy or legacy explore_rounds")
            explore_rounds = 1 if exploration_policy == "fixed-one" else 2
            self.first_explore = dspy.Predict(ExploreDataWithEvidence)
        self.exploration_policy = exploration_policy
        self.tag_model = tag_model
        self.worked_examples = worked_examples  # small models: k solved training questions with code (11-18)
        self.examples_run = examples_run  # the run the worked examples come from
        self.exact_samples = exact_samples  # small models: sample rows in their real dict form (11-18)
        self.literal_check = literal_check  # small models: name the code's strings that match no data (11-18)
        self.helpers = helpers  # small models: tag-access helper functions in the code's scope (11-18)
        self.tag_check = tag_check  # re-ask once when the counting code never reads the tags (added 11-15)
        self.robust_code = robust_code  # small models: clean up messy code replies, accept bare answers (11-18)
        self.rewrite_zero_once = rewrite_zero_once
        self.code_guidelines = code_guidelines  # give the code writer the annotation guidelines (added 11-14)
        self.term_report = term_report  # give the code writer the term report (added 11-14)
        self.scheme_examples = scheme_examples  # give terms the scheme lists as class examples that class
        self.tags_file = tags_file  # use this cached tag file instead of tagging (e.g. an earlier tagger)
        self.counting_rules = counting_rules  # learned counting conventions, appended to the guidelines
        self.dictionary_model = dictionary_model  # if set, tags pass through the term dictionary
        self.dictionary_edits = dictionary_edits  # learned term -> class edits (text), applied last
        self.explore_rounds = explore_rounds
        self.review_rounds = review_rounds
        if explore_rounds:
            self.explore = dspy.Predict(ExploreData)
            self.write_code = dspy.ChainOfThought(WriteCountingCodeAfterExplore)
        else:
            self.write_code = dspy.ChainOfThought(WriteCountingCode)
        if review_rounds:
            self.check = dspy.Predict(CheckAnswer)
            self.revise = dspy.ChainOfThought(ReviseAnswer)

    @classmethod
    def fixed(cls, tag_model, **overrides):
        """Published label-once configuration. The baseline CLI can override it for ablations."""
        options = dict(explore_rounds=2, review_rounds=0, scheme_examples=True,
                       code_guidelines=True, term_report=True, tag_check=True)
        return cls(tag_model=tag_model, **(options | overrides))

    def instruction_hash(self) -> str:
        text = self.write_code.predict.signature.instructions
        if self.explore_rounds:
            text += self.explore.signature.instructions
        if self.exploration_policy is not None:
            text += self.first_explore.signature.instructions + self.exploration_policy
        if self.review_rounds:
            text += self.check.signature.instructions + self.revise.predict.signature.instructions
        if getattr(self, "tag_check", False):
            text += IGNORES_TAGS
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]

    def _explore(self, question, reference, description, rows) -> str:
        """Up to `explore_rounds` rounds: the model writes a snippet, sees what it prints."""
        findings = ""
        for r in range(self.explore_rounds):
            snippet = clean_code(self.explore(question=question, reference=reference, data_description=description,
                                              findings=findings or "(nothing yet)").exploration_code or "")
            if not snippet.strip():
                break
            output = run_explore(snippet, rows, helpers=getattr(self, "helpers", False))
            findings += f"### Snippet {r + 1}\n{snippet}\n### Output {r + 1}\n{output}\n\n"
        return findings

    def _explore_with_evidence(self, question: str, reference: str, description: str,
                               rows: list[dict]) -> tuple[str, dict]:
        """Use one shared first probe and decide whether to request the shared follow-up."""
        inputs = {"question": question, "reference": reference, "data_description": description}

        def probe(predictor, findings):
            try:
                pred = predictor(**inputs, findings=findings)
            except AdapterParseError:
                return None, "", "parse_failed"
            snippet = clean_code(pred.exploration_code or "")
            if not snippet.strip():
                return pred, "", "empty"
            output = run_explore(snippet, rows, helpers=self.helpers, require_success=True)
            if output.startswith("ERROR:"):
                return pred, output, "execution_failed"
            status = "empty" if not output.strip() or output == "(no output)" else "executed"
            return pred, f"### Snippet\n{snippet}\n### Output\n{output}", status

        first, findings, first_status = probe(self.first_explore, "(nothing yet)")
        checks = first.evidence_checks if first is not None else []
        evidence = assess_checks(question, checks, rows)
        findings += "\n\nLocal evidence assessment: " + json.dumps(evidence, sort_keys=True)
        if evidence["status"] != "invalid":
            findings += "\nProposed checks (in assessment order): " + json.dumps(checks, sort_keys=True)
        reason = evidence["status"] if first_status == "executed" else "first_probe_failed"
        trace = {"policy": self.exploration_policy, "first_probe": first_status,
                 "decision": reason, "evidence": evidence, "rounds_requested": 1,
                 "rounds_completed": int(first_status == "executed")}
        if self.exploration_policy == "fixed-one":
            trace["decision"] = "fixed_one"
            return findings, trace
        if self.exploration_policy == "evidence" and reason == "supported":
            return findings, trace

        hint = ("Check the least-supported question condition, focusing on missing check kinds, "
                "zero-support checks or absent joint support. If the checks are supported, verify "
                "the interpretation most likely to change the count.")
        _, followup, second_status = probe(self.explore, findings + "\n\nFollow-up: " + hint)
        trace.update(rounds_requested=2, rounds_completed=trace["rounds_completed"] + int(second_status == "executed"),
                     second_probe=second_status)
        if self.exploration_policy == "fixed-two":
            trace["decision"] = "fixed_two"
        if followup:
            findings += "\n\n### Follow-up\n" + followup
        return findings, trace

    def _write(self, inputs: dict, rows: list[dict], error: str = "", attempts: int = 2,
               *, trace: list[str] | None = None):
        """Ask for counting code and run it; a failure is fed back once. Returns (code, result, error).
        With robust_code (small models): a failing reply is first cleaned up (salvage_code), a
        bare return value counts as the answer, and there is one more attempt."""
        code, result = "", {"answer": "", "counted_ids": []}
        robust = getattr(self, "robust_code", False)
        extra_attempt = robust and not dspy.settings.get("single_writer_attempt", False)
        for _ in range(attempts + int(extra_attempt)):
            try:
                spec = self.write_code(**inputs, previous_error=error)
            except (ValueError, AdapterParseError) as exc:  # empty or malformed response
                error = f"Your previous response could not be parsed: {type(exc).__name__}. Return the fields again."
                if trace is not None:
                    trace.append("parse_failed")
                continue
            code = spec.aggregation_code or ""
            try:
                check_code(code)
                result = run_code(code, rows, lenient=robust, helpers=self.helpers)
                if trace is not None:
                    trace.append("executed")
                return code, result, ""
            except AggregationError as exc:
                error = f"Your aggregation code failed: {exc}"
            fixed = salvage_code(code) if robust else None
            if fixed and fixed != clean_code(code):
                try:
                    check_code(fixed)
                    result = run_code(fixed, rows, lenient=True, helpers=self.helpers)
                    if trace is not None:
                        trace.append("salvaged")
                    return fixed, result, ""
                except AggregationError:
                    pass  # keep the original error for the next attempt
            if trace is not None:
                trace.append("execution_failed")
        return code, result, error

    def _review(self, question, inputs, rows, code, result, classes):
        """Up to `review_rounds` rounds of check, then repair (tag corrections and/or new code)."""
        log = []
        for r in range(self.review_rounds):
            summary = answer_summary(result, format_issues(question, result["answer"]))
            entry = {"round": r + 1, "answer_before": answer_text(result["answer"])}
            try:
                snippet = clean_code(self.check(question=question, data_description=inputs["data_description"],
                                                term_tags=inputs["term_tags"], code=code,
                                                answer_summary=summary).check_code or "")
                output = (run_explore(snippet, rows, extra={"counted": result["counted_ids"]}, helpers=self.helpers)
                          if snippet.strip() else "(no check)")
                rev = self.revise(**{k: inputs[k] for k in ("question", "reference", "guidelines",
                                                            "data_description", "term_tags")},
                                  code=code, answer_summary=summary,
                                  check_output=f"### Check snippet\n{snippet}\n### Output\n{output}")
            except (ValueError, AdapterParseError):
                log.append(entry | {"stopped": "unparseable response"})
                break
            new_rows, applied = apply_corrections(rows, rev.tag_corrections, classes)
            new_code = clean_code(rev.revised_code or "")
            revised = bool(new_code.strip()) and new_code != clean_code(code)
            entry |= {"check": snippet, "check_output": output[:2000], "corrected_ids": applied,
                      "code_revised": revised}
            if not applied and not revised:
                log.append(entry | {"verdict": "ok"})
                break
            for candidate in ([new_code, code] if revised else [code]):
                try:
                    result = run_code(candidate, new_rows, helpers=self.helpers)
                    rows, code = new_rows, candidate
                    entry["answer_after"] = answer_text(result["answer"])
                    break
                except AggregationError as exc:
                    entry["error"] = str(exc)
            log.append(entry)
            if "answer_after" not in entry:
                break
        return rows, code, result, log

    def forward(self, scenario_id: str, question: str):
        records = load_records(scenario_id)
        if self.tags_file:
            tags = load_tags_file(self.tags_file)
        elif self.dictionary_model:
            from harness.dictionary import dictionary_tags  # imported here: dictionary imports tagging
            tags = dictionary_tags(scenario_id, self.tag_model, self.dictionary_model)
        else:
            tags = tag_all(scenario_id, self.tag_model)
        if self.scheme_examples:
            from harness.dictionary import apply_edits, scheme_edits
            ref = load_reference()
            tags, _ = apply_edits(tags, scheme_edits(tags, ref, object_classes(ref)))
        if self.dictionary_edits:
            from harness.dictionary import apply_edits, known_terms, parse_edits
            edits = parse_edits(self.dictionary_edits, known_terms(tags), object_classes(load_reference()))
            tags, _ = apply_edits(tags, edits)
        rows = build_rows(records, tags)
        reference, description = load_reference(), describe(rows, exact=getattr(self, "exact_samples", False))
        if getattr(self, "helpers", False):
            description += HELPERS_DOC
        guidelines = load_guidelines()
        if self.counting_rules:
            guidelines += "\n\n## Counting conventions (learned from feedback on training questions)\n" + self.counting_rules
        if self.robust_code:  # small models write very long code with several alternatives
            guidelines += SHORT_CODE
        example_ids = []
        if getattr(self, "worked_examples", 0):
            from harness.examples import examples_text, load_pool, pick
            pool = load_pool(self.examples_run) if self.examples_run else load_pool()
            chosen = pick(question, pool, self.worked_examples, exclude=scenario_id, stop=_STOP)
            example_ids = [sid for sid, _, _ in chosen]
            guidelines += examples_text(chosen)
        inputs = {"question": question, "reference": reference,
                  "guidelines": guidelines if self.code_guidelines else "(not provided)",
                  "data_description": description,
                  "term_tags": term_tags(question, rows) if self.term_report else "(not provided)"}
        exploration_trace = {}
        if self.exploration_policy is not None:
            inputs["findings"], exploration_trace = self._explore_with_evidence(question, reference, description, rows)
        elif self.explore_rounds:
            inputs["findings"] = self._explore(question, reference, description, rows) or "(no exploration)"

        write = self._write
        if exploration_trace:
            writer_trace: list[str] = []
            exploration_trace["writer_attempts"] = writer_trace
            write = functools.partial(write, trace=writer_trace)
        code, result, error = write(inputs, rows)
        first_answer = "" if error else answer_text(result["answer"])
        reasks = []

        def clean_format(res):
            return not any(m in i for i in format_issues(question, res["answer"]) for m in FIXABLE)

        issues = format_issues(question, result["answer"]) if not error else []
        if any(m in i for i in issues for m in FIXABLE):  # a clear format error: ask once more
            fixed = write(inputs, rows, error="Your answer's format does not match the question: "
                                + "; ".join(issues), attempts=1)
            if not fixed[2] and clean_format(fixed[1]):
                code, result, error = fixed
                reasks.append("format")
            else:
                reasks.append("format (kept first code)")
        if self.tag_check and not error and code and not uses_tags(code):  # keyword matching only: ask once more
            fixed = write(inputs, rows, error=IGNORES_TAGS, attempts=1)
            if not fixed[2] and uses_tags(fixed[0]) and clean_format(fixed[1]):
                code, result, error = fixed
                reasks.append("tags")
            else:
                reasks.append("tags (kept first code)")
        if self.rewrite_zero_once and not error and counted_nothing(result):
            hint = ("The previous code ran and counted no work orders. Review its filters against the question "
                    "and tag schema. Zero may be correct. Return a complete revised aggregation function; "
                    f"preserve a justified zero. Previous answer: {answer_text(result['answer'])}\nPrevious code:\n{code}")
            with dspy.context(adapter=StaticFirstAdapter(use_json_adapter_fallback=False), single_writer_attempt=True):
                fixed = write(inputs, rows, error=hint, attempts=1)
            if fixed[2]:
                reasks.append("zero rewrite (kept original)")
            else:
                code, result, error = fixed
                reasks.append("zero rewrite")
        elif self.robust_code and not self.literal_check and not error and counted_nothing(result):
            mismatch = object_prefix_repair(code, rows, result["answer"], helpers=self.helpers)
            if mismatch:
                raw, canonical, expected = mismatch
                hint = f"The object class comparison uses {raw!r}. The tagged rows store {canonical!r}."
                fixed = write(inputs, rows, error=hint, attempts=1)
                if (not fixed[2] and clean_format(fixed[1]) and fixed[1].get("counted_ids_complete", True)
                        and json.dumps(fixed[1]["answer"], sort_keys=True) == json.dumps(expected["answer"], sort_keys=True)
                        and set(fixed[1]["counted_ids"]) == set(expected["counted_ids"])
                        and raw not in {n.value for n in ast.walk(ast.parse(clean_code(fixed[0])))
                                        if isinstance(n, ast.Constant) and isinstance(n.value, str)}):
                    code, result, error = fixed
                    reasks.append("nothing counted")
                else:
                    reasks.append("nothing counted (kept first code)")
        if self.robust_code and self.literal_check and not self.rewrite_zero_once and not error and counted_nothing(result):
            for broad in (False, True):  # Try an exact vocabulary rewrite locally first.
                fixed_code = rewrite_literals(code, rows, broad=broad)
                if not fixed_code:
                    continue
                try:
                    res = run_code(fixed_code, rows, lenient=True, helpers=self.helpers)
                except AggregationError:
                    continue
                if res.get("counted_ids_complete", True) and res["counted_ids"] and clean_format(res):
                    code, result = fixed_code, res
                    reasks.append("strings rewritten")
                    break
            for _ in range(2):
                if not counted_nothing(result):
                    break
                hint = nothing_counted_hint(rows) + literal_hint(code, rows)
                fixed = write(inputs, rows, error=hint, attempts=1)
                if not fixed[2] and clean_format(fixed[1]):
                    code, result, error = fixed
                    reasks.append("nothing counted")
                else:
                    reasks.append("nothing counted (kept first code)")
        log = []
        if self.review_rounds and not error and result.get("counted_ids_complete", True):
            rows, code, result, log = self._review(question, inputs, rows, code, result, object_classes(reference))

        complete = not error and result.get("counted_ids_complete", True)
        counted = set(result["counted_ids"])
        return dspy.Prediction(
            answer=answer_text(result["answer"]),
            counted_ids=result["counted_ids"],
            counted_ids_complete=bool(complete),
            code=code,
            aggregation_error=error,
            format_issues=format_issues(question, result["answer"]) if not error else [],
            first_answer=first_answer,
            reasks=reasks,
            review=log,
            counted_profile=profile([r for r in rows if r["id"] in counted]) if complete else {},
            instruction_hash=self.instruction_hash(),
            examples=example_ids,
            **({"exploration": exploration_trace, "exploration_findings": inputs["findings"]}
               if exploration_trace else {}),
        )


def profile(rows: list[dict], top: int = 8) -> dict:
    """What the counted rows look like, by tag class and word. Used as GEPA feedback."""
    words = collections.Counter(w for r in rows for w in set((r["text"] or "").lower().split()) if len(w) > 2)
    return {
        "n": len(rows),
        **{k: collections.Counter(p["class"] for r in rows for p in r[k]).most_common(top) for k in KINDS},
        "words": words.most_common(15),
    }
