"""Tag every work-order note once, MaintIE style, and cache the tags.

The tagger never sees a question. All scenarios over the same notes reuse the same
tags, so a scenario run only has to write counting code (see harness/label_once.py).

The tagger gets the public MaintIE scheme (knowledge/maintie_reference.md) and annotation
guidelines (knowledge/maintie_guidelines.md), and returns per note, as MaintIE does:
  entities   [text span, class path]; nested entities allowed ("centrifugal pump" and "pump")
  relations  [head index, relation, tail index]: contains, hasPart, hasPatient, hasAgent,
             hasProperty, isA

Stored per note, by kind (class forms):
  objects     PhysicalObject path without "PhysicalObject / " ("PhysicalObject" if generic)
  activities  leaf (Replace, Repair, ...), or MaintenanceActivity / SupportingActivity / Activity
  states      leaf (FailedState, DegradedState, UndesirableState, ...), or State
  processes   DesirableProcess, UndesirableProcess, or Process
  properties  DesirableProperty, UndesirableProperty, or Property
  relations   {"type", "head": {"i", "kind", "text", "class"}, "tail": {...}}

    uv run python -m harness.tagging --scenario 51 --model anthropic/claude-opus-5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

import dspy
from dspy.utils.exceptions import AdapterParseError

from common.adapter import StaticFirstAdapter
from common.cost import cost, usd
from common.lm import make_lm
from common.paths import out_dir
from harness.program import load_guidelines, load_reference
from harness.records import load_records

ACTIVITIES = ["Activity", "MaintenanceActivity", "SupportingActivity",
              "Adjust", "Calibrate", "Diagnose", "Inspect", "Replace", "Repair", "Service", "Admin", "Assemble",
              "Isolate", "Measure", "Modify", "Move", "Operate", "Perform", "Teamwork"]
STATES = ["State", "DesirableState", "NormalState", "UndesirableState", "DegradedState", "FailedState"]
PROCESSES = ["Process", "DesirableProcess", "UndesirableProcess"]
PROPERTIES = ["Property", "DesirableProperty", "UndesirableProperty"]
KINDS = ("objects", "activities", "states", "processes", "properties")
NON_OBJECT = {"Activity": ("activities", ACTIVITIES), "State": ("states", STATES),
              "Process": ("processes", PROCESSES), "Property": ("properties", PROPERTIES)}
RELATIONS = {"contains": "contains", "haspart": "hasPart", "hasproperty": "hasProperty", "isa": "isA",
             "haspatient": "hasPatient", "hasparticipanthaspatient": "hasPatient",
             "hasagent": "hasAgent", "hasparticipanthasagent": "hasAgent"}


class TagNotes(dspy.Signature):
    """Annotate maintenance work-order notes exactly as the MaintIE expert annotators did,
    following the scheme (reference) and the annotation guidelines.

    Entities: every PhysicalObject, Activity, State, Process and Property in the note, as
    [text span, class path] with the most specific class the context supports (when the
    context is ambiguous, use the more general class, as the guidelines say). Annotate at
    the most granular level ("engine oil" is "engine" and "oil") and include nested entities
    that stand on their own ("centrifugal pump" and "pump"). Follow the guidelines on what is
    a State versus a Process (e.g. "leaking", "not working", "vibrating" are processes).

    Relations: [head index, relation, tail index] between entities of the same note, using
    contains, hasPart, hasPatient, hasAgent, hasProperty, isA with the guidelines' direction
    (e.g. "replace broken pump": replace -hasPatient-> pump, broken -hasPatient-> pump).

    Return exactly one object per note, in order, none skipped; empty lists when nothing applies."""

    reference: str = dspy.InputField(desc="MaintIE scheme: entity classes with definitions and examples.")
    guidelines: str = dspy.InputField(desc="MaintIE annotation guidelines the experts followed.")
    notes: str = dspy.InputField(desc="One note per line: '<n><TAB><text>'")
    note_tags: list[dict] = dspy.OutputField(
        desc='One object per note: {"n": <n>, "entities": [[text, class path], ...], '
             '"relations": [[head index, relation, tail index], ...]} (indices into that note\'s entities, from 0)')


def object_classes(reference: str) -> set[str]:
    rows = re.findall(r"^\| PhysicalObject / ([^|]+?) \|", reference, flags=re.M)
    return {re.sub(r"\s*/\s*", " / ", r.strip()) for r in rows}


def _canon(value: str, allowed: list[str]) -> str | None:
    v = re.sub(r"[^a-z]", "", str(value).lower().split("/")[-1])
    for a in allowed:
        if re.sub(r"[^a-z]", "", a.lower()) == v:
            return a
    return None


def _canon_object(value: str, classes: set[str]) -> str | None:
    v = re.sub(r"\s*/\s*", " / ", str(value).strip())
    if v == "PhysicalObject":
        return "PhysicalObject"
    v = v.removeprefix("PhysicalObject / ")
    if v in classes:
        return v
    leaf = v.split(" / ")[-1].lower()
    hits = [c for c in classes if c.split(" / ")[-1].lower() == leaf]
    return hits[0] if len(hits) == 1 else None


def classify(cls: str, classes: set[str]) -> tuple[str, str] | None:
    """Class path -> (kind, canonical class), or None if it is not a MaintIE class."""
    parts = [p for p in re.split(r"\s*/\s*", str(cls).strip()) if p]
    if not parts:
        return None
    if parts[0] in NON_OBJECT:
        kind, allowed = NON_OBJECT[parts[0]]
        c = _canon(parts[-1], allowed)
        return (kind, c) if c else None
    if parts[0] == "PhysicalObject":
        c = _canon_object(" / ".join(parts), classes)
        return ("objects", c) if c else None
    for kind, allowed in NON_OBJECT.values():  # a bare leaf such as "FailedState"
        c = _canon(parts[-1], allowed)
        if c and len(parts) == 1:
            return kind, c
    c = _canon_object(" / ".join(parts), classes)
    return ("objects", c) if c else None


def _as_entity(ent):
    """[text, class path]. Small models sometimes send {"text": ..., "class": ...} instead."""
    if isinstance(ent, dict):
        text = next((ent[k] for k in ("text", "span") if k in ent), None)
        cls = next((ent[k] for k in ("class", "class_path", "type") if k in ent), None)
        return [text, cls] if text is not None and cls is not None else ent
    return ent


def _as_relation(rel):
    """[head index, relation, tail index]. Small models sometimes send
    {"head_index": 0, "relation": "hasPart", "tail_index": 2} instead."""
    if isinstance(rel, dict):
        head = next((rel[k] for k in ("head", "head_index", "h") if k in rel), None)
        kind = next((rel[k] for k in ("relation", "type", "rel") if k in rel), None)
        tail = next((rel[k] for k in ("tail", "tail_index", "t") if k in rel), None)
        return [head, kind, tail]
    return rel


def parse_note(item: dict, classes: set[str], lenient: bool = False) -> dict | None:
    """Validate one note's entities and relations. Strict: anything invalid rejects the note
    (it is asked again). Lenient (the retry): invalid entities and relations are dropped."""
    out = {k: [] for k in KINDS}
    entities: dict[int, dict] = {}
    for idx, ent in enumerate(item.get("entities") or []):
        ent = _as_entity(ent)
        ok = isinstance(ent, (list, tuple)) and len(ent) == 2
        kc = classify(ent[1], classes) if ok else None
        if kc is None:
            if lenient:
                continue
            return None
        kind, cls = kc
        e = {"i": idx, "kind": kind, "text": str(ent[0]), "class": cls}
        entities[idx] = e
        out[kind].append({"text": e["text"], "class": cls, "i": idx})
    relations = []
    for rel in item.get("relations") or []:
        rel = _as_relation(rel)
        ok = isinstance(rel, (list, tuple)) and len(rel) == 3
        rtype = RELATIONS.get(re.sub(r"[^a-z]", "", str(rel[1]).lower())) if ok else None
        try:
            head, tail = (entities.get(int(rel[0])), entities.get(int(rel[2]))) if ok else (None, None)
        except (TypeError, ValueError):
            head = tail = None
        if rtype is None or head is None or tail is None:
            if lenient:
                continue
            return None
        relations.append({"type": rtype, "head": head, "tail": tail})
    out["relations"] = relations
    return out


def _tag_batch(predict, lm, reference, guidelines, classes, batch, lenient=False, fallback=None) -> dict[int, dict]:
    """Tag one batch. With `fallback` (a dict), a note that fails the strict check but has
    usable entities is kept there in its lenient form, for when the retry fails too."""
    notes = "\n".join(f"{n}\t{t}" for n, t in batch)
    with dspy.context(lm=lm, adapter=StaticFirstAdapter()):
        try:
            raw = predict(reference=reference, guidelines=guidelines, notes=notes).note_tags or []
        except (ValueError, AdapterParseError):
            raw = []
    wanted = {n for n, _ in batch}
    got: dict[int, dict] = {}
    for item in raw:
        try:
            n = int(item.get("n"))
        except (AttributeError, TypeError, ValueError):
            continue
        if n in wanted and n not in got:
            tags = parse_note(item, classes, lenient)
            if tags is not None:
                got[n] = tags
            elif fallback is not None:
                loose = parse_note(item, classes, lenient=True)
                if any(loose[k] for k in KINDS):
                    fallback[n] = loose
    return got


def tags_path(scenario_id: str, model: str) -> "os.PathLike":
    """Cache key: the notes themselves (not the manifest text), the knowledge files, the
    tagging instructions and the model. Scenarios over the same notes share one tag file."""
    notes = json.dumps([(r["wonum"], r["description"]) for r in load_records(scenario_id)])
    key = hashlib.sha1("\n".join([notes, load_reference(), load_guidelines(), TagNotes.__doc__, model])
                       .encode("utf-8")).hexdigest()[:16]
    path = out_dir() / "cache"
    path.mkdir(exist_ok=True)
    return path / f"tags_{key}.json"


def _write_json(path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def _run_batches(fn, batches, threads, tags, save) -> None:
    """Run batches in parallel, saving after each one. If any batch raises (e.g. the API
    refuses the request), finish the rest, save, and re-raise so a rerun can resume."""
    errors = []
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = [pool.submit(fn, b) for b in batches]
        for fut in as_completed(futures):
            try:
                tags.update(fut.result())
            except Exception as exc:  # noqa: BLE001 - reported after saving progress
                errors.append(exc)
            save()
    if errors:
        raise RuntimeError(f"tagging stopped, progress saved ({len(tags)} notes); rerun to resume. "
                           f"First error: {errors[0]}") from errors[0]


def tag_all(scenario_id: str, model: str, batch_size: int = 60, threads: int = 4) -> dict:
    """Tag every note for the scenario's data (cached; resumes from saved progress).
    Returns {wonum: tags}."""
    path = tags_path(scenario_id, model)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["tags"]
    partial = path.with_name(path.stem + ".partial.json")
    done = json.loads(partial.read_text(encoding="utf-8")) if partial.exists() else {}
    tags: dict[int, dict] = {int(n): t for n, t in done.get("tags", {}).items()}
    spent = done.get("spent", {"calls": 0, "input_tokens": 0, "output_tokens": 0})

    records = load_records(scenario_id)
    reference, guidelines = load_reference(), load_guidelines()
    classes = object_classes(reference)
    lm = make_lm(model, max_tokens=32000)
    predict = dspy.Predict(TagNotes)
    notes = [(n, r["description"] or "") for n, r in enumerate(records, start=1)]

    def usage() -> dict:
        return {"calls": spent["calls"] + lm.calls, "input_tokens": spent["input_tokens"] + lm.input_tokens,
                "output_tokens": spent["output_tokens"] + lm.output_tokens,
                "cache_read_tokens": spent.get("cache_read_tokens", 0) + getattr(lm, "cache_read_tokens", 0),
                "cache_write_tokens": spent.get("cache_write_tokens", 0) + getattr(lm, "cache_write_tokens", 0)}

    def save() -> None:
        _write_json(partial, {"model": model, "spent": usage(), "tags": {str(n): t for n, t in tags.items()}})

    todo = [(n, t) for n, t in notes if n not in tags]
    if done:
        print(f"resuming: {len(tags)} notes already tagged, {len(todo)} to go")
    fallback: dict[int, dict] = {}
    _run_batches(lambda b: _tag_batch(predict, lm, reference, guidelines, classes, b, fallback=fallback),
                 [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)], threads, tags, save)
    missing = [(n, t) for n, t in notes if n not in tags]
    step = min(30, batch_size)  # the retry never uses larger batches than the first pass
    _run_batches(lambda b: _tag_batch(predict, lm, reference, guidelines, classes, b, lenient=True),
                 [missing[i:i + step] for i in range(0, len(missing), step)], 1, tags, save)
    # Small models: a note whose retry failed or came back empty keeps the usable part of its first answer.
    used_fallback = [n for n, loose in fallback.items() if n not in tags or not any(tags[n][k] for k in KINDS)]
    for n in used_fallback:
        tags[n] = fallback[n]
    still = [n for n, _ in notes if n not in tags]

    result = {
        "model": model, **usage(), "reasked": len(missing), "first_answer_kept": len(used_fallback),
        "untagged": [records[n - 1]["wonum"] for n in still],
        "tags": {records[n - 1]["wonum"]: t for n, t in tags.items()},
    }
    _write_json(path, result)
    partial.unlink(missing_ok=True)
    n_ent = sum(len(t[k]) for t in tags.values() for k in KINDS)
    n_rel = sum(len(t["relations"]) for t in tags.values())
    spend = cost(model, result["input_tokens"], result["output_tokens"], result["cache_read_tokens"],
                 result["cache_write_tokens"])
    print(f"tagged {len(tags)}/{len(notes)} notes with {model}: {result['calls']} calls, "
          f"{result['input_tokens']} in ({result['cache_read_tokens']} cached) / {result['output_tokens']} out "
          f"tokens, cost {usd(spend)}; re-asked {len(missing)}, "
          f"untagged {len(still)}; "
          f"{n_ent / max(1, len(tags)):.2f} entities and {n_rel / max(1, len(tags)):.2f} relations per note")
    return result["tags"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", required=True, help="any non-test scenario whose data to tag")
    p.add_argument("--model", required=True)
    p.add_argument("--batch-size", type=int, default=60)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    tag_all(a.scenario, a.model, a.batch_size, a.threads)


if __name__ == "__main__":
    main()
