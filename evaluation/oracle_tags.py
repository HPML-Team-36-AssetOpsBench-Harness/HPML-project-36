"""Build an oracle tag file from the expert MaintIE annotations (evaluator only).

The frozen label-once harness reads its note tags from a file (`--tags-file`). This script
writes a file in the same format, but with the expert annotations in place of the model's
tags. Running the unchanged harness on it once separates the two sources of error:

  predicted tags  -> closeness P   (the frozen method as measured)
  oracle tags     -> closeness O   (same method, perfect tags)
  O - P           error that comes from the tags
  1 - O           error that remains with perfect tags: reading the question, writing the
                  counting code, and answer-key noise

The expert annotations are the answer key, so this file is evaluator-only:
- Never import it from harness/ or optimize/, and never feed its output to GEPA or to any
  tuning step. All scenarios share the same notes, so oracle tags would leak into Test.
- Run it on Train and Val only. Test stays sealed.
- Input and output stay outside the repo (the output must be under HARNESS_OUT_DIR).
- It prints counts only, never note text.

The input is the MaintIE release format: a JSON list of
  {"text": str, "tokens": [str], "entities": [{"start", "end", "type"}],
   "relations": [{"head", "tail", "type"}]}
Work orders are matched to annotated notes by normalized text.

    uv run python -m evaluation.oracle_tags --gold /private/gold_release.json --scenario 1 \
        --out "$HARNESS_OUT_DIR/cache/tags_oracle.json"
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from common.paths import out_dir

ORACLE_MODEL = "oracle/maintie-expert"


def normalize(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).split())


def end_inclusive(items: list[dict]) -> bool:
    """MaintIE spans are end-exclusive token offsets. Treat a file as end-inclusive only if
    some span would otherwise be empty or run past its tokens."""
    for item in items:
        n = len(item.get("tokens") or [])
        for e in item.get("entities") or []:
            if int(e["end"]) <= int(e["start"]) or int(e["end"]) > n:
                return True
    return False


def to_tagger_item(item: dict, inclusive: bool) -> dict:
    """One annotated note -> the tagger's raw shape {"entities": [[text, class]], "relations": [[h, type, t]]}."""
    tokens = item.get("tokens") or str(item.get("text", "")).split()
    entities = []
    for e in item.get("entities") or []:
        start, end = int(e["start"]), int(e["end"]) + (1 if inclusive else 0)
        entities.append([" ".join(tokens[start:end]), str(e["type"])])
    relations = [[int(r["head"]), str(r["type"]), int(r["tail"])] for r in item.get("relations") or []]
    return {"entities": entities, "relations": relations}


def build(gold: list[dict], records: list[dict]) -> dict:
    """Tag file content ({"model", "tags", ...}) and counts. Unmatched work orders get no tags."""
    from harness.program import load_reference
    from harness.tagging import KINDS, object_classes, parse_note

    classes = object_classes(load_reference())
    inclusive = end_inclusive(gold)
    by_text: dict[str, dict] = {}
    for item in gold:
        by_text.setdefault(normalize(item.get("text") or " ".join(item.get("tokens") or [])), item)

    tags, unmatched = {}, []
    stats = {"entities_in": 0, "entities_kept": 0, "relations_in": 0, "relations_kept": 0}
    for r in records:
        item = by_text.get(normalize(r.get("description")))
        if item is None:
            unmatched.append(r["wonum"])
            continue
        raw = to_tagger_item(item, inclusive)
        parsed = parse_note(raw, classes, lenient=True)  # same validation as the model's tags
        tags[r["wonum"]] = parsed
        stats["entities_in"] += len(raw["entities"])
        stats["entities_kept"] += sum(len(parsed[k]) for k in KINDS)
        stats["relations_in"] += len(raw["relations"])
        stats["relations_kept"] += len(parsed["relations"])
    return {"model": ORACLE_MODEL, "end_inclusive": inclusive, "matched": len(tags),
            "work_orders": len(records), "untagged": unmatched, **stats, "tags": tags}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gold", required=True, help="expert annotations (MaintIE release format), outside the repo")
    p.add_argument("--scenario", required=True, help="any Train or Val scenario whose work orders to tag")
    p.add_argument("--out", required=True, help="tag file to write, under HARNESS_OUT_DIR")
    p.add_argument("--min-coverage", type=float, default=0.99,
                   help="fail if fewer than this share of work orders match an annotated note")
    a = p.parse_args(argv)

    out = Path(a.out).expanduser().resolve()
    if not out.is_relative_to(out_dir()):
        raise SystemExit("--out must be under HARNESS_OUT_DIR")
    from harness.records import load_records  # refuses Test scenarios

    gold = json.loads(Path(a.gold).expanduser().read_text(encoding="utf-8"))
    result = build(gold, load_records(a.scenario))
    coverage = result["matched"] / max(1, result["work_orders"])
    print(f"matched {result['matched']}/{result['work_orders']} work orders ({coverage:.1%}); "
          f"entities kept {result['entities_kept']}/{result['entities_in']}, relations kept "
          f"{result['relations_kept']}/{result['relations_in']}; end-inclusive spans: {result['end_inclusive']}")
    if coverage < a.min_coverage:
        raise SystemExit(f"coverage {coverage:.1%} is below --min-coverage {a.min_coverage:.0%}; nothing written")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    os.replace(tmp, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
