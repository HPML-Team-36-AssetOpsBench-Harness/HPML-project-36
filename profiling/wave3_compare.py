"""Compare Wave 3 probe outputs without printing tokens or vocabulary vectors."""

from __future__ import annotations

import argparse
import base64
import json
import zlib
from pathlib import Path

import numpy as np

from common.paths import out_dir


def logits(record: dict) -> np.ndarray:
    return np.frombuffer(zlib.decompress(base64.b64decode(record["logits_f32_zlib"])),
                         dtype="<f4").reshape(record["shape"])


def compare(reference: dict, candidate: dict) -> dict:
    expected, actual = reference["ids"], candidate["ids"]
    mismatch = next((step for step, tokens in enumerate(zip(expected, actual), 1)
                     if tokens[0] != tokens[1]), None)
    if mismatch is None and len(expected) != len(actual):
        mismatch = min(len(expected), len(actual)) + 1
    count = min(mismatch or len(expected), len(expected), len(actual))
    if count == 0:
        raise ValueError("No same-prefix logit positions")
    ref, cand = logits(reference)[:count], logits(candidate)[:count]
    delta = np.abs(ref.astype(np.float64) - cand)
    ref_top_two = np.sort(np.partition(ref, -2, axis=1)[:, -2:], axis=1)
    margins = ref_top_two[:, 1] - ref_top_two[:, 0]
    coverage = candidate["coverage"]
    return {
        "compared_positions": count,
        "max_logit_abs_diff": float(delta.max()),
        "mean_logit_abs_diff": float(delta.mean()),
        "reference_min_top1_margin": float(margins.min()),
        "reference_mean_top1_margin": float(margins.mean()),
        "top1_flip_count": int(np.count_nonzero(ref.argmax(axis=1) != cand.argmax(axis=1))),
        "first_greedy_mismatch_step": mismatch,
        "exact_greedy_parity": mismatch is None,
        "coverage": coverage,
    }


def read_capture(path: str) -> dict:
    resolved = Path(path).resolve(strict=True)
    if not resolved.is_relative_to(out_dir()):
        raise ValueError("Probe captures must stay under HARNESS_OUT_DIR")
    with resolved.open(encoding="utf-8") as stream:
        result = [line.removeprefix("WAVE3_RESULT=") for line in stream if line.startswith("WAVE3_RESULT=")]
    if len(result) != 1:
        raise ValueError("Expected one completed probe result")
    return json.loads(result[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("candidates", nargs="+")
    args = parser.parse_args()
    baseline = read_capture(args.reference)
    reference = baseline["cases"]["pure"]
    rows = []
    for path in [args.reference, *args.candidates]:
        candidate = read_capture(path)
        for case, data in candidate["cases"].items():
            rows.append({"case": case, "k": candidate["k"], "packed": candidate["packed"]}
                        | compare(reference, data))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
