"""The knowledge the label-once method gets, packaged for the "same knowledge" controls.

The label-once method answers from three pieces of knowledge:
  1. the public MaintIE scheme (knowledge/maintie_reference.md),
  2. the public MaintIE annotation guidelines (knowledge/maintie_guidelines.md),
  3. the per-note MaintIE tags made once by the tag model (the frozen tags file),
     optionally with the scheme's own example terms forced to their class (--scheme-examples).

The two controls get exactly these pieces and nothing question-specific (no term report,
no exploration findings, no worked examples, no code helpers):
  - harness/direct.py: every note, with its tags, in one prompt; the model answers directly.
  - stirrup + knowledge: the AssetOpsBench stirrup agent with prompt.md appended to its system
    prompt and the tags as a JSON file in its code workspace (STIRRUP_KNOWLEDGE_DIR in the fork).

Levels:
  reference  pieces 1 and 2 only (what the knowledge text alone does)
  tags       pieces 1, 2 and 3 (the same knowledge as label-once)

    uv run python -m harness.knowledge_pack --tags-file TAGS.json --level tags --out DIR [--scheme-examples]

DIR (private, outside the repo) gets prompt.md and, for --level tags, workspace/maintie_tags.json.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from harness.label_once import load_tags_file
from harness.program import load_guidelines, load_reference
from harness.tagging import KINDS, object_classes

LEVELS = ("none", "reference", "tags")
TAGS_WORKSPACE_FILE = "maintie_tags.json"

# The same guidance the label-once code writer gets about the tags (WriteCountingCode).
TAG_GUIDANCE = (
    "Every work order has already been tagged, following the reference (the MaintIE scheme) and the "
    "annotation guidelines the expert annotators used: its physical objects and their classes, activities, "
    "states, processes and properties, and the relations between them (which object a state, process or "
    "activity applies to, part-of, contains, ...). The answer key was computed from tags like these, not "
    "from keyword matching on the question's wording. Map the question onto the tag classes and relations: "
    "decide which tags select the records to count and which exclude them. Where the question puts one of "
    "its own words in a different category than the tags do, follow the tags and the reference, and treat "
    "the question's words as hints. Use the note text only when no tag captures what the question asks."
)


def prepared_tags(tags_file: str, scheme_examples: bool = False) -> dict:
    """{wonum: tags} as label-once sees them (scheme example terms applied when asked)."""
    tags = load_tags_file(tags_file)
    if scheme_examples:
        from harness.dictionary import apply_edits, scheme_edits
        ref = load_reference()
        tags, _ = apply_edits(tags, scheme_edits(tags, ref, object_classes(ref)))
    return tags


def vocabulary(tags: dict) -> str:
    """Tag classes and relation types with their counts over all tagged notes."""
    counts = {k: collections.Counter(p["class"] for t in tags.values() for p in t.get(k, [])) for k in KINDS}
    rels = collections.Counter(f"{r['type']}: {r['head']['kind']} -> {r['tail']['kind']}"
                               for t in tags.values() for r in t.get("relations", []))
    lines = [f"{k}: " + ", ".join(f"{c} ({n})" for c, n in counts[k].most_common()) for k in KINDS]
    lines.append("relations: " + ", ".join(f"{c} ({n})" for c, n in rels.most_common()))
    return "\n".join(lines)


TAG_FORMAT = (
    "Tags per work order: objects, activities, states, processes, properties are lists of "
    "{'text': span, 'class': class, 'i': index} (object classes are PhysicalObject paths without the leading "
    "'PhysicalObject / '; 'PhysicalObject' alone means a generic object; nested entities appear separately, "
    "e.g. 'centrifugal pump' and 'pump'). relations is a list of {'type': relation, 'head': entity, "
    "'tail': entity}, each entity {'i', 'kind', 'text', 'class'}, kind one of "
    "objects/activities/states/processes/properties. Types: hasPatient (activity/state/process -> the object "
    "it affects), hasAgent, hasPart (whole -> part), contains (container -> contents), hasProperty "
    "(object -> property), isA (specific -> general)."
)


def knowledge_sections(level: str, tags: dict | None = None) -> dict[str, str]:
    """The knowledge texts for a level: reference, guidelines, and (level tags) the tag guidance."""
    if level not in LEVELS:
        raise ValueError(f"unknown knowledge level {level!r}")
    if level == "none":
        return {}
    out = {"reference": load_reference(), "guidelines": load_guidelines()}
    if level == "tags":
        if tags is None:
            raise ValueError("level 'tags' needs the tags")
        out["tag_guidance"] = (TAG_GUIDANCE + "\n\n" + TAG_FORMAT + "\n\nTag vocabulary (class: number of tags):\n"
                               + vocabulary(tags))
    return out


def stirrup_prompt(level: str, tags: dict | None = None) -> str:
    s = knowledge_sections(level, tags)
    parts = ["## MaintIE scheme (reference)\n\n" + s["reference"],
             "## MaintIE annotation guidelines\n\n" + s["guidelines"]]
    if level == "tags":
        parts.append(
            "## MaintIE tags for every work order\n\n"
            f"The code workspace holds `knowledge/{TAGS_WORKSPACE_FILE}`: a JSON object mapping each work "
            "order's wonum to its tags. Join it to the work orders you fetch through the tools by wonum. "
            "Load it with code_exec; never print it whole.\n\n" + s["tag_guidance"])
    return "\n\n".join(parts) + "\n"


def write_pack(out: Path, level: str, tags_file: str | None = None, scheme_examples: bool = False) -> Path:
    if level not in ("reference", "tags"):
        raise ValueError("a stirrup knowledge pack is level 'reference' or 'tags'")
    tags = prepared_tags(tags_file, scheme_examples) if level == "tags" else None
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompt.md").write_text(stirrup_prompt(level, tags), encoding="utf-8")
    if tags is not None:
        ws = out / "workspace"
        ws.mkdir(exist_ok=True)
        (ws / TAGS_WORKSPACE_FILE).write_text(json.dumps(tags, separators=(",", ":")), encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", choices=("reference", "tags"), default="tags")
    p.add_argument("--tags-file", help="frozen tags JSON (required for --level tags)")
    p.add_argument("--scheme-examples", action="store_true",
                   help="apply the scheme's example terms to the tags, as label-once --scheme-examples does")
    p.add_argument("--out", required=True, help="output folder, outside the repo (it holds private tags)")
    args = p.parse_args(argv)
    if args.level == "tags" and not args.tags_file:
        p.error("--level tags needs --tags-file")
    out = Path(args.out).expanduser().resolve()
    repo = Path(__file__).resolve().parent.parent
    if out == repo or repo in out.parents:
        p.error(f"--out must be outside the repo: {out}")
    write_pack(out, args.level, args.tags_file, args.scheme_examples)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
