"""Numeric preflight and promotion checks for the Wave 3C experiment."""

from __future__ import annotations

import re
from collections.abc import Mapping
from statistics import mean

MIN_STARTUP_KV = 115_000
RECOVERY_FIELDS = ("adapter_parse_failures", "writer_python_parse_failures", "writer_retries")


def startup_kv_tokens(startup_log: str) -> int:
    counts = re.findall(r"GPU KV cache size: ([\d,]+) tokens", startup_log)
    if len(counts) != 1:
        raise ValueError("Expected exactly one startup KV capacity line")
    return int(counts[0].replace(",", ""))


def train_gate(control: Mapping, candidate: Mapping, paired_deltas: list[float]) -> dict:
    if len(paired_deltas) != 32:
        raise ValueError("Promotion requires all 32 paired scores")
    for row in (control, candidate):
        phases = row["predictor_output_tokens"]
        if (row["attempted_questions"] != 32 or not phases or
                sum(phases.values()) != row["client_out_tokens"] or
                not row["client_out_tokens"] or not phases.get("aggregation_code")):
            raise ValueError("Promotion requires 32 scored rows and reconciled phase tokens")
        if any(type(row.get(key)) is not int or row[key] < 0 for key in RECOVERY_FIELDS):
            raise ValueError("Missing or invalid parse/retry counts")

    writer_drop = 1 - candidate["predictor_output_tokens"]["aggregation_code"] / control[
        "predictor_output_tokens"]["aggregation_code"]
    total_drop = 1 - candidate["client_out_tokens"] / control["client_out_tokens"]
    recovered_control = sum(control[key] for key in RECOVERY_FIELDS)
    recovered_candidate = sum(candidate[key] for key in RECOVERY_FIELDS)
    delta = mean(paired_deltas)
    token_gate = (4 * candidate["predictor_output_tokens"]["aggregation_code"]
                  <= 3 * control["predictor_output_tokens"]["aggregation_code"]
                  or 20 * candidate["client_out_tokens"] <= 17 * control["client_out_tokens"])
    reliability_gate = (candidate["terminal_gate_failures"] == 0 and recovered_candidate <= recovered_control)
    quality_gate = delta >= -0.015 - 1e-12
    return {"writer_token_reduction": writer_drop, "total_token_reduction": total_drop,
            "recovery_events_control": recovered_control, "recovery_events_candidate": recovered_candidate,
            "paired_delta_closeness": delta, "token_gate": token_gate,
            "reliability_gate": reliability_gate, "quality_gate": quality_gate,
            "promote": token_gate and reliability_gate and quality_gate}
