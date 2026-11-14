"""Label-once harness: notes are tagged once (harness/tagging.py); per question, one model
call writes counting code over the tagged rows, and code produces the answer.

GEPA optimizes the instructions of `write_code` only. The tags are fixed inputs.
"""

from __future__ import annotations

import collections
import hashlib
import json

import dspy

from harness.aggregate import AggregationError, answer_text, check_code, run_code
from harness.program import RAW_FIELDS, load_reference
from harness.records import load_records
from harness.tagging import KINDS, tag_all

N_SAMPLES = 20


class WriteCountingCode(dspy.Signature):
    """You answer a counting question about maintenance work orders. Every work order has
    already been tagged, following the reference (the MaintIE scheme the expert annotators
    used), with its physical objects and their classes, activities, states, processes and
    properties. The answer key was computed from tags like these, not from keyword matching
    on the question's wording. Map the question onto the tag classes: decide which tags
    select the records to count and which exclude them. Where the question's own word lists
    or definitions disagree with the reference categories, follow the reference categories
    and treat the question's words as hints. Use the note text only when no tag captures
    what the question asks. Write aggregate(rows) that returns {'answer': <answer in exactly
    the format the question asks for>, 'counted_ids': [<id of every row that contributed>]}.
    Do all counting, grouping, sorting, percentages and rounding in the code."""

    question: str = dspy.InputField()
    reference: str = dspy.InputField(desc="MaintIE scheme: class definitions and examples.")
    data_description: str = dspy.InputField(desc="Row format, tag vocabulary with counts, and sample rows.")
    previous_error: str = dspy.InputField(desc="Error from the last attempt, or empty.")
    aggregation_code: str = dspy.OutputField(
        desc="Python source defining aggregate(rows). Standard library only: json, math, collections, re, "
             "statistics, itertools.")


def build_rows(records: list[dict], tags: dict) -> list[dict]:
    rows = []
    for r in records:
        t = tags.get(r["wonum"]) or {k: [] for k in KINDS}
        rows.append({"id": r["wonum"], "text": r["description"], **{k: r.get(k) for k in RAW_FIELDS},
                     **{k: t.get(k, []) for k in KINDS}, "tagged": r["wonum"] in tags})
    return rows


def describe(rows: list[dict]) -> str:
    counts = {k: collections.Counter(p["class"] for r in rows for p in r[k]) for k in KINDS}
    lines = [
        f"There are {len(rows)} rows, one per work order. Each row is a dict:",
        "- id: work-order number (unique); text: the technician's short note",
        "- assetnum (string or null), location, status, worktype (strings), wopriority (int)",
        "- objects, activities, states, processes, properties: lists of {'text': span, 'class': class}",
        "  (object classes are PhysicalObject paths without the leading 'PhysicalObject / ')",
        "- tagged: False if tagging failed for this row (its tag lists are empty)",
        "",
        "Tag vocabulary (class: number of rows' tags):",
    ]
    for k in KINDS:
        lines.append(f"{k}: " + ", ".join(f"{c} ({n})" for c, n in counts[k].most_common()))
    step = max(1, len(rows) // N_SAMPLES)
    lines += ["", "Sample rows:"]
    for r in rows[::step][:N_SAMPLES]:
        lines.append(json.dumps({"text": r["text"], **{k: [[p["text"], p["class"]] for p in r[k]] for k in KINDS}}))
    return "\n".join(lines)


class LabelOnceProgram(dspy.Module):
    def __init__(self, tag_model: str):
        super().__init__()
        self.tag_model = tag_model
        self.write_code = dspy.ChainOfThought(WriteCountingCode)

    def instruction_hash(self) -> str:
        text = self.write_code.predict.signature.instructions
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]

    def forward(self, scenario_id: str, question: str):
        records = load_records(scenario_id)
        rows = build_rows(records, tag_all(scenario_id, self.tag_model))
        reference, description = load_reference(), describe(rows)

        error, code, result = "", "", {"answer": "", "counted_ids": []}
        for _ in range(2):
            spec = self.write_code(question=question, reference=reference, data_description=description,
                                   previous_error=error)
            code = spec.aggregation_code or ""
            try:
                check_code(code)
                result = run_code(code, rows)
                error = ""
                break
            except AggregationError as exc:
                error = f"Your aggregation code failed: {exc}"

        counted = set(result["counted_ids"])
        counted_rows = [r for r in rows if r["id"] in counted]
        return dspy.Prediction(
            answer=answer_text(result["answer"]),
            counted_ids=result["counted_ids"],
            code=code,
            aggregation_error=error,
            counted_profile=profile(counted_rows),
            instruction_hash=self.instruction_hash(),
        )


def profile(rows: list[dict], top: int = 8) -> dict:
    """What the counted rows look like, by tag class and word. Used as GEPA feedback."""
    words = collections.Counter(w for r in rows for w in set((r["text"] or "").lower().split()) if len(w) > 2)
    return {
        "n": len(rows),
        **{k: collections.Counter(p["class"] for r in rows for p in r[k]).most_common(top) for k in KINDS},
        "words": words.most_common(15),
    }
