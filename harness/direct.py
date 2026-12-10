"""Control: full-text direct answer with the same knowledge as label-once.

Every work order (raw fields, note text and, at level "tags", its MaintIE tags) goes into
one prompt with the knowledge texts (harness/knowledge_pack.py). The model reads them and
answers in one call: no code, no exploration, no review. This isolates what the label-once
workflow adds on top of the knowledge itself.

    uv run python -m harness.run --split val --program direct --direct-knowledge tags \
        --tags-file TAGS.json --scheme-examples --task-model tokenrouter/qwen/qwen3.5-9b \
        --temperature 0 --reasoning off --max-tokens 32000 --name direct-tags-qwen
"""

from __future__ import annotations

import re

import dspy

from harness.knowledge_pack import LEVELS, knowledge_sections, prepared_tags
from harness.label_once import build_rows, format_issues
from harness.program import RAW_FIELDS
from harness.records import load_records
from harness.tagging import KINDS, tag_all

_KIND_SHORT = {"objects": "obj", "activities": "act", "states": "state", "processes": "proc", "properties": "prop"}
NOT_PROVIDED = "(not provided)"


class DirectAnswer(dspy.Signature):
    """You answer a counting question about maintenance work orders. All work orders are
    listed below, one per line. Read every line, decide which work orders the question asks
    about, count them yourself, and give the final answer in exactly the format the question
    asks for (a number, or the JSON the question describes). Use the reference, the
    annotation guidelines and the tag guidance when they are provided. Return only the
    answer: no explanation in the answer field."""

    question: str = dspy.InputField()
    reference: str = dspy.InputField(desc="MaintIE scheme: class definitions and examples.")
    guidelines: str = dspy.InputField(desc="MaintIE annotation guidelines the tags follow.")
    tag_guidance: str = dspy.InputField(desc="How the per-note tags were made, their format and vocabulary.")
    work_orders: str = dspy.InputField(desc="Every work order, one per line.")
    answer: str = dspy.OutputField(desc="The final answer only, in the format the question asks for.")


def _entity(p: dict) -> str:
    return f"{p['text']}={p['class']}"


def row_line(row: dict, with_tags: bool) -> str:
    """One compact line per work order."""
    fields = " | ".join(f"{k}={row[k]}" for k in RAW_FIELDS if row.get(k) not in (None, ""))
    line = f"{row['id']} | {fields} | {row['text']!r}" if fields else f"{row['id']} | {row['text']!r}"
    if not with_tags:
        return line
    if not row.get("tagged", True):
        return line + " | tags: (tagging failed)"
    parts = [f"{_KIND_SHORT[k]}: " + "; ".join(_entity(p) for p in row[k]) for k in KINDS if row[k]]
    if row["relations"]:
        parts.append("rel: " + "; ".join(f"{r['head']['text']} -{r['type']}-> {r['tail']['text']}"
                                         for r in row["relations"]))
    return line + (" | " + " | ".join(parts) if parts else " | tags: (none)")


def work_orders_text(rows: list[dict], with_tags: bool) -> str:
    head = (f"{len(rows)} work orders. Line format: wonum | raw fields | note text"
            + (" | tags by kind (span=class) | relations (head -type-> tail)" if with_tags else ""))
    return head + "\n" + "\n".join(row_line(r, with_tags) for r in rows)


_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def clean_answer(text: str) -> str:
    return _FENCE.sub("", str(text or "").strip()).strip()


class DirectAnswerProgram(dspy.Module):
    def __init__(self, knowledge: str = "tags", tags_file: str | None = None, tag_model: str | None = None,
                 scheme_examples: bool = False):
        super().__init__()
        if knowledge not in LEVELS:
            raise ValueError(f"knowledge must be one of {LEVELS}")
        if knowledge == "tags" and not (tags_file or tag_model):
            raise ValueError("knowledge 'tags' needs a tags file or a tag model")
        self.knowledge = knowledge
        self.tags_file = tags_file
        self.tag_model = tag_model
        self.scheme_examples = scheme_examples
        self.answer = dspy.ChainOfThought(DirectAnswer)

    def _tags(self, scenario_id: str) -> dict:
        if self.knowledge != "tags":
            return {}
        if self.tags_file:
            return prepared_tags(self.tags_file, self.scheme_examples)
        tags = tag_all(scenario_id, self.tag_model)
        if self.scheme_examples:
            from harness.dictionary import apply_edits, scheme_edits
            from harness.program import load_reference
            from harness.tagging import object_classes
            ref = load_reference()
            tags, _ = apply_edits(tags, scheme_edits(tags, ref, object_classes(ref)))
        return tags

    def forward(self, scenario_id: str, question: str):
        tags = self._tags(scenario_id)
        rows = build_rows(load_records(scenario_id), tags)
        sections = knowledge_sections(self.knowledge, tags if self.knowledge == "tags" else None)
        pred = self.answer(question=question,
                           reference=sections.get("reference", NOT_PROVIDED),
                           guidelines=sections.get("guidelines", NOT_PROVIDED),
                           tag_guidance=sections.get("tag_guidance", NOT_PROVIDED),
                           work_orders=work_orders_text(rows, with_tags=self.knowledge == "tags"))
        answer = clean_answer(pred.answer)
        return dspy.Prediction(answer=answer, counted_ids=[], counted_ids_complete=False,
                               aggregation_error="", format_issues=format_issues(question, answer),
                               reasoning=getattr(pred, "reasoning", ""), knowledge=self.knowledge)
