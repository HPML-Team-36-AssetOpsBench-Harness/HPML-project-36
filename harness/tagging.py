"""Tag every work-order note once, MaintIE style, and cache the tags.

The tagger never sees a question. All scenarios over the same notes reuse the same
tags, so a scenario run only has to write counting code (see harness/label_once.py).

Tags per note (pairs of [text span, class]):
  objects     PhysicalObject class path from the reference, without the "PhysicalObject / " prefix
  activities  Adjust, Calibrate, Diagnose, Inspect, Replace, Repair, Service, Admin, Assemble,
              Isolate, Measure, Modify, Move, Operate, Perform, Teamwork
  states      DesirableState, NormalState, UndesirableState, DegradedState, FailedState
  processes   DesirableProcess, UndesirableProcess
  properties  DesirableProperty, UndesirableProperty

    uv run python -m harness.tagging --scenario 51 --model anthropic/claude-opus-5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import dspy
from dspy.utils.exceptions import AdapterParseError

from common.lm import make_lm
from common.paths import out_dir
from harness.program import load_reference
from harness.records import load_records

ACTIVITIES = ["Adjust", "Calibrate", "Diagnose", "Inspect", "Replace", "Repair", "Service", "Admin", "Assemble",
              "Isolate", "Measure", "Modify", "Move", "Operate", "Perform", "Teamwork"]
STATES = ["DesirableState", "NormalState", "UndesirableState", "DegradedState", "FailedState"]
PROCESSES = ["DesirableProcess", "UndesirableProcess"]
PROPERTIES = ["DesirableProperty", "UndesirableProperty"]
KINDS = ("objects", "activities", "states", "processes", "properties")


class TagNotes(dspy.Signature):
    """Annotate maintenance work-order notes with the MaintIE scheme in the reference, the way
    the expert annotators did. For each note, list every physical object, activity, state,
    process and property mentioned or clearly implied, as [text span, class] pairs.
    Objects: use the most specific PhysicalObject class from the reference that fits the
    object's inherent function, written as a path without the leading "PhysicalObject / ",
    e.g. "GuidingObject / MechanicalEnergyGuidingObject". Activities: the leaf activity class
    (Replace, Repair, Inspect, Service, ...). States, processes and properties: the class
    name (FailedState, DegradedState, UndesirableProcess, UndesirableProperty, ...).
    Decide classes by meaning and the reference's definitions, not by surface keywords.
    Return exactly one object per note, in order, none skipped; use empty lists when a
    kind is absent."""

    reference: str = dspy.InputField(desc="MaintIE annotation scheme the experts followed.")
    notes: str = dspy.InputField(desc="One note per line: '<n><TAB><text>'")
    note_tags: list[dict] = dspy.OutputField(
        desc='One object per note: {"n": <n>, "objects": [[text, class]], "activities": [[text, class]], '
             '"states": [[text, class]], "processes": [[text, class]], "properties": [[text, class]]}')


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
    v = re.sub(r"\s*/\s*", " / ", str(value).strip()).removeprefix("PhysicalObject / ")
    if v in classes:
        return v
    leaf = v.split(" / ")[-1].lower()
    hits = [c for c in classes if c.split(" / ")[-1].lower() == leaf]
    return hits[0] if len(hits) == 1 else None


def clean_tags(item: dict, classes: set[str], lenient: bool = False) -> dict | None:
    """Validate one note's tags. Strict: any bad pair rejects the note (it is asked again).
    Lenient (the retry): bad pairs are dropped and the rest kept."""
    out = {}
    rules = {"activities": ACTIVITIES, "states": STATES, "processes": PROCESSES, "properties": PROPERTIES}
    for kind in KINDS:
        pairs = []
        for pair in item.get(kind) or []:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                if lenient:
                    continue
                return None
            text, cls = str(pair[0]), pair[1]
            cls = _canon_object(cls, classes) if kind == "objects" else _canon(cls, rules[kind])
            if cls is None:
                if lenient:
                    continue
                return None
            pairs.append({"text": text, "class": cls})
        out[kind] = pairs
    return out


def _tag_batch(predict, lm, reference, classes, batch, lenient=False) -> dict[int, dict]:
    notes = "\n".join(f"{n}\t{t}" for n, t in batch)
    with dspy.context(lm=lm):
        try:
            raw = predict(reference=reference, notes=notes).note_tags or []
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
            tags = clean_tags(item, classes, lenient)
            if tags is not None:
                got[n] = tags
    return got


def tags_path(scenario_id: str, model: str) -> "os.PathLike":
    """Cache key: the notes themselves (not the manifest text), the reference, the tagging
    instructions and the model. Scenarios over the same notes share one tag file."""
    notes = json.dumps([(r["wonum"], r["description"]) for r in load_records(scenario_id)])
    key = hashlib.sha1("\n".join([notes, load_reference(), TagNotes.__doc__, model]).encode("utf-8")).hexdigest()[:16]
    path = out_dir() / "cache"
    path.mkdir(exist_ok=True)
    return path / f"tags_{key}.json"


def tag_all(scenario_id: str, model: str, batch_size: int = 100, threads: int = 4) -> dict:
    """Tag every note for the scenario's data (cached). Returns {wonum: tags}."""
    path = tags_path(scenario_id, model)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["tags"]
    records = load_records(scenario_id)
    reference = load_reference()
    classes = object_classes(reference)
    lm = make_lm(model, max_tokens=32000)
    predict = dspy.Predict(TagNotes)
    notes = [(n, r["description"] or "") for n, r in enumerate(records, start=1)]
    batches = [notes[i:i + batch_size] for i in range(0, len(notes), batch_size)]

    tags: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for got in pool.map(lambda b: _tag_batch(predict, lm, reference, classes, b), batches):
            tags.update(got)
    missing = [(n, t) for n, t in notes if n not in tags]
    for i in range(0, len(missing), 50):
        tags.update(_tag_batch(predict, lm, reference, classes, missing[i:i + 50], lenient=True))
    still = [n for n, _ in notes if n not in tags]

    result = {
        "model": model, "calls": lm.calls, "input_tokens": lm.input_tokens, "output_tokens": lm.output_tokens,
        "untagged": [records[n - 1]["wonum"] for n in still],
        "tags": {records[n - 1]["wonum"]: t for n, t in tags.items()},
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    os.replace(tmp, path)
    print(f"tagged {len(tags)}/{len(notes)} notes with {model}: {lm.calls} calls, "
          f"{lm.input_tokens} in / {lm.output_tokens} out tokens; untagged {len(still)}")
    return result["tags"]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenario", required=True, help="any non-test scenario whose data to tag")
    p.add_argument("--model", required=True)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    tag_all(a.scenario, a.model, a.batch_size, a.threads)


if __name__ == "__main__":
    main()
