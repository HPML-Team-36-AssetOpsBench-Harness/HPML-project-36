"""Capture private vLLM completions and replay candidate Train-only cutoffs."""

from __future__ import annotations

import argparse
import ast
import bisect
import json
import os
import re
from collections import Counter
from pathlib import Path

from common.paths import out_dir

MARKER = "\n[[ ## completed ## ]]"
HEADER = re.compile(r"(?m)^[ \t]*\[\[ ## (\w+) ## \]\][ \t]*")
FENCE = re.compile(r"(?m)^[ \t]*```(?:python|py)?[ \t]*\r?\n(.*?)(^[ \t]*```[ \t]*)(?=\r?$)", re.S)


def private_observer(directory: Path, sid: str, rep: int):
    directory = directory.resolve(strict=True)
    if not directory.is_relative_to(out_dir()) or not str(sid).isascii() or not str(sid).isdecimal():
        raise ValueError("Completion capture requires a scenario file under HARNESS_OUT_DIR")
    path = directory / f"private-completions-{sid}-{rep}.jsonl"
    first = True

    def observe(response, attempt):
        nonlocal first
        if response is None or attempt is None:
            return
        choice, = response["choices"]
        message = choice["message"]
        record = {
            "phase": attempt.phase,
            "format": attempt.output_format,
            "text": message.get("content") or "",
            "provider_reasoning": message.get("reasoning_content"),
            "token_ids": choice.get("token_ids"),
            "output_tokens": response["usage"]["completion_tokens"],
            "finish": choice["finish_reason"],
        }
        # Windows has no O_NOFOLLOW, so refuse a symlinked capture file explicitly there.
        nofollow = getattr(os, "O_NOFOLLOW", 0)
        if not nofollow and path.is_symlink():
            raise ValueError("completion capture file must not be a symlink")
        mode = os.O_WRONLY | nofollow | (os.O_CREAT | os.O_EXCL if first else os.O_APPEND)
        with os.fdopen(os.open(path, mode, 0o600), "a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        first = False

    return observe


def _unicode_to_byte() -> dict[str, int]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = bs + list(range(256, 256 + 256 - len(bs)))
    bs.extend(byte for byte in range(256) if byte not in bs)
    return dict(zip(map(chr, chars), bs, strict=True))


BYTE_VALUES = _unicode_to_byte()


def token_offsets(tokenizer, ids: list[int], text: str) -> tuple[list[int], int]:
    """Return original token start byte offsets and the count of omitted special tokens."""
    special = {index for index, item in tokenizer.get_added_tokens_decoder().items() if item.special}
    decoded = bytearray()
    offsets = []
    for token_id in ids:
        if token_id not in special:
            token = tokenizer.id_to_token(token_id)
            offsets.append(len(decoded))
            decoded.extend(BYTE_VALUES[character] for character in token)
    if bytes(decoded) != text.encode("utf-8"):
        raise ValueError("Captured text differs from pinned tokenizer decoding")
    return offsets, len(ids) - len(offsets)


def _json_fields(text: str) -> list[tuple[str, int, int]]:
    start = text.find("{")
    if start < 0:
        return []
    decoder = json.JSONDecoder()
    index = start + 1
    fields = []
    try:
        while True:
            index += len(text[index:]) - len(text[index:].lstrip())
            if text[index] == "}":
                return fields
            key, end = decoder.raw_decode(text, index)
            colon = end + len(text[end:]) - len(text[end:].lstrip())
            if text[colon] != ":":
                return []
            start = colon + 1
            start += len(text[start:]) - len(text[start:].lstrip())
            value, end = decoder.raw_decode(text, start)
            inner = int(isinstance(value, str))
            fields.append((key, start + inner, end - inner))
            index = end + len(text[end:]) - len(text[end:].lstrip())
            if text[index] == "}":
                return fields
            if text[index] != ",":
                return []
            index += 1
    except (ValueError, IndexError):
        return []


def _chat_fields(text: str) -> list[tuple[str, int, int]]:
    headers = list(HEADER.finditer(text))
    return [
        (header[1], header.end(), headers[index + 1].start() if index + 1 < len(headers) else len(text))
        for index, header in enumerate(headers)
    ]


def _repeat_ratio(ids: list[int], n: int) -> float:
    grams = list(zip(*(ids[index:] for index in range(n))))
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def analyze(record: dict, tokenizer) -> dict:
    import dspy
    from dspy.utils.exceptions import AdapterParseError

    from harness.aggregate import AggregationError, check_code, clean_code, salvage_code
    from harness.label_once import ExploreData, WriteCountingCodeAfterExplore

    writer = record["phase"] == "final_count"
    signature = (dspy.ChainOfThought(WriteCountingCodeAfterExplore).predict.signature if writer else ExploreData)
    code_field = "aggregation_code" if writer else "exploration_code"
    chat = record["format"] == "chat"
    adapter = dspy.ChatAdapter() if chat else dspy.JSONAdapter()
    text, ids = record["text"], record["token_ids"]
    if ids is None or len(ids) != record["output_tokens"]:
        raise ValueError("Served token IDs do not reconcile with completion usage")
    offsets, special = token_offsets(tokenizer, ids, text)

    def before(end: int) -> int:
        return bisect.bisect_left(offsets, len(text[:end].encode("utf-8")))

    fields = Counter()
    ranges = _chat_fields(text) if chat else _json_fields(text)
    code_range = None
    for name, start, end in ranges:
        if name in signature.output_fields:
            fields[name] += before(end) - before(start)
            if name == code_field and code_range is None:
                code_range = (start, end)
    fields["other_or_protocol"] = len(offsets) - sum(fields.values())
    fields["omitted_special"] = special

    def parsed_code(value: str) -> str | None:
        try:
            code = clean_code(adapter.parse(signature, value)[code_field])
        except (AdapterParseError, ValueError):
            return None
        if writer:
            try:
                check_code(code)
            except AggregationError:
                return salvage_code(code)
        else:
            try:
                ast.parse(code)
            except (SyntaxError, ValueError):
                return None
        return code

    original = parsed_code(text)
    marker = text.find(MARKER) if chat else -1
    blocks = list(FENCE.finditer(text, *code_range)) if chat and code_range else []
    block = next((candidate for candidate in reversed(blocks) if clean_code(candidate[0]) == original), None)
    if block is None and len(blocks) == 1:
        block = blocks[0]
    boundaries = {
        "completion_marker": marker + len(MARKER) if marker >= 0 else None,
        "closing_fence": block.end() if block else None,
    }
    cutoffs = {}
    for name, end in boundaries.items():
        if end is None:
            continue
        matched = original is not None and parsed_code(text[:end]) == original
        # A token overlapping the cutoff has already been generated.
        saved = len(ids) - before(end) if matched else 0
        cutoffs[name] = {"identical": matched, "tokens_saved": saved}

    anatomy = {"unfenced_visible": len(offsets)}
    if block:
        start, end = block.span(1)
        anatomy = {"pre_code": before(start), "code": before(end) - before(start),
                   "closing_fence": before(block.end()) - before(end),
                   "post_fence": len(offsets) - before(block.end())}
    elif code_range and original is not None:
        start, end = code_range
        anatomy = {"pre_code": before(start), "unfenced_code_field": before(end) - before(start),
                   "post_code_field": len(offsets) - before(end)}
    anatomy["post_marker_overlap"] = len(offsets) - before(boundaries["completion_marker"]) if marker >= 0 else 0
    anatomy["omitted_special"] = special
    result = {"phase": record["phase"], "format": record["format"], "finish": record["finish"],
              "total": len(ids), "fields": fields, "anatomy": anatomy, "cutoffs": cutoffs}
    if record["finish"] == "length":
        result["length_diagnostics"] = {
            "repeat_4": _repeat_ratio(ids, 4), "repeat_8": _repeat_ratio(ids, 8),
            "wonum_literals": len(re.findall(r"""['"]wonum['"]|\bWO\d+\b""", text, re.I)),
            "closed_fence": block is not None, "parsed_python": original is not None,
        }
    return result


def main() -> None:
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    session = args.session.resolve(strict=True)
    if not session.is_relative_to(out_dir()):
        raise ValueError("Session must be under HARNESS_OUT_DIR")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rows = []
    for path in sorted(session.glob("private-completions-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                metrics = analyze(json.loads(line), tokenizer)
                rows.append({"case": path.stem.removeprefix("private-completions-"), "call": number} | metrics)
    if not rows:
        raise SystemExit("No private completions captured")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
