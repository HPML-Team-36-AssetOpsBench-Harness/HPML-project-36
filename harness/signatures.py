"""DSPy signatures of the label-and-count harness.

The two docstrings are the instructions GEPA rewrites. The MaintIE reference is an
input field, so optimization cannot change it.
"""

from __future__ import annotations

import dspy
import pydantic


class LabelField(pydantic.BaseModel):
    name: str = pydantic.Field(description="snake_case name, not one of the raw field names")
    description: str = pydantic.Field(description="what is decided about ONE note")
    values: list[str] = pydantic.Field(description="closed set of allowed values, including one for 'not applicable'")


class InterpretQuestion(dspy.Signature):
    """You prepare a counting task over maintenance work-order notes. The question says what
    to count and gives the exact output format. The reference lists the categories the
    expert annotators used, and the answer key follows those categories. Where the
    question's own definitions or word lists disagree with the reference, follow the
    reference and treat the question's lists as hints. Decide which facts must be known
    about each single note to answer the question, and define them as label fields with
    closed value sets. Write a labeling guide for judging one note at a time by its
    meaning, not by keywords. Then write aggregate(rows). Each row is a dict with the raw
    fields, the note text and the labels. It returns the answer in exactly the format the
    question asks for, plus the ids of every note that contributed. Do all counting,
    grouping, sorting, percentages and rounding in the code."""

    question: str = dspy.InputField()
    reference: str = dspy.InputField(desc="Public category list the expert annotators followed.")
    record_fields: str = dspy.InputField(desc="Raw fields available on every work order, with sample notes.")
    previous_error: str = dspy.InputField(desc="Error from the last attempt, or empty.")
    label_fields: list[LabelField] = dspy.OutputField()
    labeling_guide: str = dspy.OutputField(desc="How to label ONE note. Self-contained.")
    aggregation_code: str = dspy.OutputField(
        desc="Python source defining aggregate(rows) -> {'answer': <answer in the question's format>, "
             "'counted_ids': [<id of every row that contributed>]}. Standard library only: json, math, "
             "collections, re, statistics, itertools. A label may be None if a note could not be labeled.")


class LabelNotes(dspy.Signature):
    """Label each maintenance note. Judge the note by what it means, the way an expert
    annotator following the reference would. Do not match keywords. Use only the allowed
    values. Return exactly one object per note, in the same order, with no note skipped."""

    labeling_guide: str = dspy.InputField()
    label_fields: str = dspy.InputField(desc="Field name, meaning and allowed values.")
    reference: str = dspy.InputField()
    notes: str = dspy.InputField(desc="One note per line: '<n><TAB><text>'")
    note_labels: list[dict] = dspy.OutputField(desc="One object per note: {'n': <n>, '<field>': '<value>', ...}")
