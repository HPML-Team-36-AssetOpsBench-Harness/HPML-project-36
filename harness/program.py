"""The label-and-count harness as a DSPy program.

question -> InterpretQuestion (label fields, labeling guide, aggregation code)
notes    -> LabelNotes in batches (one label set per note)
rows     -> aggregation code in a subprocess -> answer + counted ids

The model never counts. It sees notes as numbers 1..N and never the work-order IDs;
code maps the numbers back.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import dspy
from dspy.utils.exceptions import AdapterParseError

from harness.aggregate import AggregationError, answer_text, check_code, run_code
from harness.pipeline import verify
from harness.records import load_records
from harness.signatures import InterpretQuestion, LabelNotes

REFERENCE_FILE = Path(__file__).resolve().parent.parent / "knowledge" / "maintie_reference.md"
GUIDELINES_FILE = REFERENCE_FILE.with_name("maintie_guidelines.md")
RAW_FIELDS = ("assetnum", "location", "status", "worktype", "wopriority")
RESERVED = {"id", "text", "n", "wonum", "description", *RAW_FIELDS}
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
N_SAMPLES = 25


class SpecError(Exception):
    pass


def _load_knowledge(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return re.sub(r"^<!--.*?-->\s*", "", text, flags=re.S)


def load_reference() -> str:
    """Public MaintIE scheme: entity classes and relations."""
    return _load_knowledge(REFERENCE_FILE)


def load_guidelines() -> str:
    """Public MaintIE annotation guidelines: how the experts applied the scheme."""
    return _load_knowledge(GUIDELINES_FILE)


def describe_records(records: list[dict]) -> str:
    step = max(1, len(records) // N_SAMPLES)
    samples = "\n".join(f"- {r['description']}" for r in records[::step][:N_SAMPLES])
    return (
        f"There are {len(records)} work orders. Each row passed to aggregate(rows) has:\n"
        "- id: work-order number (string, unique)\n"
        "- text: the short maintenance note written by a technician\n"
        "- assetnum: asset id (string or null)\n"
        "- location, status, worktype: strings\n"
        "- wopriority: integer\n"
        "- one key per label field you define, holding one of its allowed values (or None)\n\n"
        f"Sample notes (every {step}th):\n{samples}"
    )


def _norm(value) -> str:
    return re.sub(r"[\s\-]+", "_", str(value).strip().lower())


def validate_spec(spec) -> list[dict]:
    fields = [f.model_dump() if hasattr(f, "model_dump") else dict(f) for f in (spec.label_fields or [])]
    if not fields:
        raise SpecError("label_fields is empty")
    names = [f.get("name", "") for f in fields]
    if len(set(names)) != len(names):
        raise SpecError(f"duplicate label field names: {names}")
    for f in fields:
        if not _NAME.match(f.get("name", "")) or f["name"] in RESERVED:
            raise SpecError(f"bad label field name {f.get('name')!r}: use snake_case, not one of {sorted(RESERVED)}")
        values = [str(v) for v in f.get("values") or []]
        if len(values) < 2:
            raise SpecError(f"label field {f['name']!r} needs at least two allowed values")
        f["values"] = values
    try:
        check_code(spec.aggregation_code or "")
    except AggregationError as exc:
        raise SpecError(str(exc)) from exc
    return fields


def fields_text(fields: list[dict]) -> str:
    return "\n".join(f"- {f['name']}: {f['description']} Allowed values: {' | '.join(f['values'])}" for f in fields)


class LabelCountProgram(dspy.Module):
    def __init__(self, batch_size: int = 150):
        super().__init__()
        self.batch_size = batch_size
        self.interpret = dspy.ChainOfThought(InterpretQuestion)
        self.label = dspy.Predict(LabelNotes)

    # ── stages ──

    def _interpret(self, question: str, reference: str, record_fields: str, error: str = ""):
        spec = self.interpret(question=question, reference=reference, record_fields=record_fields,
                              previous_error=error)
        return spec, validate_spec(spec)

    def _interpret_with_retry(self, question, reference, record_fields, error=""):
        try:
            return self._interpret(question, reference, record_fields, error)
        except (SpecError, ValueError) as exc:
            return self._interpret(question, reference, record_fields, f"{error}\n{exc}".strip())

    def _label_batch(self, guide: str, ftext: str, reference: str, batch: list[tuple[int, str]],
                     fields: list[dict]) -> dict[int, dict]:
        allowed = {f["name"]: {_norm(v): v for v in f["values"]} for f in fields}
        notes = "\n".join(f"{n}\t{text}" for n, text in batch)
        try:
            raw = self.label(labeling_guide=guide, label_fields=ftext, reference=reference, notes=notes).note_labels or []
        except (ValueError, AdapterParseError):
            raw = []
        wanted = {n for n, _ in batch}
        out: dict[int, dict] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                n = int(item.get("n"))
            except (TypeError, ValueError):
                continue
            if n not in wanted or n in out:
                continue
            labels = {}
            for name, values in allowed.items():
                v = values.get(_norm(item.get(name, "")))
                if v is None:
                    break
                labels[name] = v
            else:
                out[n] = labels
        return out

    def _label_all(self, guide, fields, reference, notes: list[tuple[int, str]]) -> tuple[dict[int, dict], dict]:
        ftext = fields_text(fields)
        labels: dict[int, dict] = {}
        for start in range(0, len(notes), self.batch_size):
            labels.update(self._label_batch(guide, ftext, reference, notes[start:start + self.batch_size], fields))
        missing = [(n, t) for n, t in notes if n not in labels]
        reasked = len(missing)
        for start in range(0, len(missing), self.batch_size):
            labels.update(self._label_batch(guide, ftext, reference, missing[start:start + self.batch_size], fields))
        still = [n for n, _ in notes if n not in labels]
        return labels, {"reasked": reasked, "unlabeled": len(still)}

    # ── forward ──

    def forward(self, scenario_id: str, question: str):
        records = load_records(scenario_id)
        reference = load_reference()
        record_fields = describe_records(records)
        notes = [(n, r["description"] or "") for n, r in enumerate(records, start=1)]

        spec, fields = self._interpret_with_retry(question, reference, record_fields)
        labels, label_checks = self._label_all(spec.labeling_guide, fields, reference, notes)

        def build_rows(fields):
            rows = []
            for n, r in enumerate(records, start=1):
                row = {"id": r["wonum"], "text": r["description"], **{k: r.get(k) for k in RAW_FIELDS}}
                row.update({f["name"]: (labels.get(n) or {}).get(f["name"]) for f in fields})
                rows.append(row)
            return rows

        error = ""
        try:
            result = run_code(spec.aggregation_code, build_rows(fields))
        except AggregationError as exc:
            error = f"Your aggregation code failed: {exc}. Keep the same label_fields and fix the code."
            spec2, fields2 = self._interpret_with_retry(question, reference, record_fields, error)
            if [(f["name"], f["values"]) for f in fields2] != [(f["name"], f["values"]) for f in fields]:
                spec, fields = spec2, fields2
                labels, label_checks = self._label_all(spec.labeling_guide, fields, reference, notes)
            else:
                spec = spec2
            try:
                result = run_code(spec.aggregation_code, build_rows(fields))
                error = ""
            except AggregationError as exc2:
                error = str(exc2)
                result = {"answer": "", "counted_ids": []}

        labeled_ids = [records[n - 1]["wonum"] for n in labels]
        checks = {**label_checks, **verify([r["wonum"] for r in records], labeled_ids), "aggregation_error": error}
        value_counts = {f["name"]: _value_counts(labels, f["name"]) for f in fields}
        return dspy.Prediction(
            answer=answer_text(result["answer"]),
            counted_ids=result["counted_ids"],
            spec={"label_fields": fields, "labeling_guide": spec.labeling_guide,
                  "aggregation_code": spec.aggregation_code},
            note_labels={records[n - 1]["wonum"]: v for n, v in labels.items()},
            value_counts=value_counts,
            checks=checks,
        )


def _value_counts(labels: dict[int, dict], name: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for v in labels.values():
        key = str(v.get(name))
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def prediction_to_json(pred) -> str:
    return json.dumps({k: pred[k] for k in ("answer", "counted_ids", "spec", "value_counts", "checks", "note_labels")},
                      indent=1, default=str)
