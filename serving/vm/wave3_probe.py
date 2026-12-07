"""Collect raw target logits and scheduler coverage for the Wave 3 L4 probe.

Provide one frozen Track 1A chat request on stdin. Redirect stdout to a file
under the local private HARNESS_OUT_DIR, or pipe it directly to an analyzer.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import json
import os
import sys
import zlib
from collections import Counter
from time import monotonic

from vllm import LLM, SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler

REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
STEPS = 12


class ProbeScheduler(Scheduler):
    """Arrange the requested rows and exercise the real preemption method."""

    def schedule(self):
        held = None
        for request in tuple(self.running):
            if request.request_id.startswith("mixed-control"):
                request.spec_token_ids = []
            if (request.request_id.startswith("replay-target") and request.num_output_tokens >= 4
                    and request.num_preemptions == 0):
                self.running.remove(request)
                self._preempt_request(request, monotonic())
                # Real preemption leaves the request unscheduled for this step.
                self.waiting.remove_request(request)
                held = request
        running = {request.request_id: request.num_output_tokens for request in self.running}
        output = super().schedule()
        if held is not None:
            output.preempted_req_ids.add(held.request_id)
            self.waiting.prepend_request(held)
        row = {
            "rows": {key: {"q_len": count,
                           "was_decoding": running.get(key, 0) > 0,
                           "generated_before": running.get(key, 0),
                           "drafts": len(output.scheduled_spec_decode_tokens.get(key, ()))}
                     for key, count in output.num_scheduled_tokens.items()},
            "forced_replay": held is not None,
            "resumed": len(output.scheduled_cached_reqs.resumed_req_ids),
        }
        with open(os.environ["WAVE3_SCHEDULER_TRACE"], "a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        return output


def collect(engine, prompt: list[int], batch: str, deadline: float, *, observe_control: bool = False):
    import numpy as np

    params = SamplingParams(temperature=0, max_tokens=STEPS, ignore_eos=True, logprobs=-1,
                            detokenize=False)
    # add_request returns the internal scheduler ID; step exposes the external ID.
    name = f"{batch}-target"
    engine.add_request(name, {"prompt_token_ids": prompt}, params)
    target = None
    control = None
    steps = []
    partner_added = False
    while engine.has_unfinished_requests():
        if monotonic() >= deadline:
            raise TimeoutError("Warm GDN probe exceeded the time box")
        for request in engine.step():
            if request.request_id == "mixed-control" and request.outputs:
                control = request.outputs[0]
            if request.request_id != name or not request.outputs:
                continue
            target = request.outputs[0]
            steps.append(len(target.token_ids))
        if batch == "mixed" and target is not None and len(target.token_ids) >= 1 and not partner_added:
            control_prompt = prompt if observe_control else prompt[:-1]
            engine.add_request("mixed-control", {"prompt_token_ids": control_prompt}, params)
            partner_added = True
    if observe_control:
        target = control
    if target is None or len(target.token_ids) != STEPS:
        raise RuntimeError("Probe target failed to complete the fixed-length generation")
    vectors = []
    for logprobs in target.logprobs:
        if min(logprobs) != 0 or max(logprobs) + 1 != len(logprobs):
            raise RuntimeError("Full-vocabulary logits were not returned")
        vectors.append(np.fromiter((logprobs[index].logprob for index in range(len(logprobs))),
                                   dtype="<f4", count=len(logprobs)))
    logits = np.stack(vectors)
    return {"ids": list(target.token_ids), "shape": logits.shape,
            "logits_f32_zlib": base64.b64encode(zlib.compress(logits.tobytes(), level=1)).decode(),
            "output_positions_by_step": steps}


def coverage(rows: list[dict]) -> dict:
    counts = Counter()
    reclassified_control_steps = []
    for step in rows:
        values = step["rows"].values()
        widths = [row["q_len"] for row in values if row["drafts"]]
        counts.update(f"verifier_q{width}" for width in widths)
        has_decode = any(row["was_decoding"] and row["q_len"] == 1 and not row["drafts"] for row in values)
        counts["mixed_prefill_decode"] += has_decode and any(
            not row["was_decoding"] and row["q_len"] > 1 and not row["drafts"] for row in values
        )
        counts["mixed_spec_non_spec_decode"] += bool(widths) and has_decode
        if widths:
            reclassified_control_steps.extend(
                row["generated_before"] + 1 for key, row in step["rows"].items()
                if key.startswith("mixed-control") and row["was_decoding"]
                and row["q_len"] == 1 and not row["drafts"]
            )
        counts["forced_replay"] += step["forced_replay"]
        counts["resumed"] += step["resumed"]
    return dict(counts) | {"reclassified_control_steps": reclassified_control_steps}


def spec_counters(llm) -> dict:
    names = {"vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_accepted_tokens"}
    counts = Counter()
    for metric in llm.get_metrics():
        if metric.name in names:
            counts[metric.name] += metric.value
    return dict(counts)


def main():
    import tempfile
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, choices=[0, 2, 3], required=True)
    parser.add_argument("--packed", type=int, choices=[0, 1], default=1)
    parser.add_argument("--warm-seconds", type=float, default=60)
    parser.add_argument("--mixed-control-only", action="store_true",
                        help="measure the non-speculative row with the same prefix as the pure baseline")
    args = parser.parse_args()
    if args.mixed_control_only and not args.k:
        parser.error("--mixed-control-only requires speculative verification")
    os.environ["VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE"] = str(args.packed)
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    request = json.load(sys.stdin)
    model = "Qwen/Qwen3.5-9B"
    spec = {"method": "mtp", "num_speculative_tokens": args.k, "revision": REVISION} if args.k else None
    with tempfile.TemporaryDirectory(prefix="wave3-scheduler-") as directory, contextlib.redirect_stdout(sys.stderr):
        trace = Path(directory) / "scheduler.jsonl"
        os.environ["WAVE3_SCHEDULER_TRACE"] = str(trace)
        llm = LLM(model=model, revision=REVISION, tokenizer_revision=REVISION, dtype="bfloat16",
                  max_model_len=32768, max_num_seqs=4, gpu_memory_utilization=0.965, seed=0,
                  enable_prefix_caching=False, limit_mm_per_prompt={"image": 0, "video": 0},
                  max_logprobs=-1, logprobs_mode="raw_logits", speculative_config=spec,
                  scheduler_cls="wave3_probe.ProbeScheduler", async_scheduling=False, disable_log_stats=False)
        prompt = llm.get_tokenizer().apply_chat_template(
            request["messages"], tokenize=True, add_generation_prompt=True, return_dict=False,
            **request["chat_template_kwargs"],
        )
        if hasattr(prompt, "input_ids"):
            prompt = prompt.input_ids
        started = monotonic()
        deadline = started + args.warm_seconds
        cases = ["pure", "mixed"]
        if args.k == 0 and args.packed == 1:
            cases.append("replay")
        if args.mixed_control_only:
            cases = ["mixed"]
        output = {"k": args.k, "packed": args.packed, "cases": {}}
        for batch in cases:
            trace.write_text("")
            before = spec_counters(llm)
            data = collect(llm.llm_engine, prompt, batch, deadline, observe_control=args.mixed_control_only)
            rows = [json.loads(line) for line in trace.read_text().splitlines()]
            after = spec_counters(llm)
            counts = {name: value - before.get(name, 0) for name, value in after.items()}
            data["coverage"] = coverage(rows) | counts
            if args.k:
                data["coverage"]["rejected_or_discarded_drafts"] = (
                    counts.get("vllm:spec_decode_num_draft_tokens", 0)
                    - counts.get("vllm:spec_decode_num_accepted_tokens", 0)
                )
            label = "mixed-non-spec-row" if args.mixed_control_only else batch
            output["cases"][label] = data
            checkpoint = {"k": args.k, "packed": args.packed, "batch": label,
                          "data": data, "active_seconds": monotonic() - started}
            print("WAVE3_CASE=" + json.dumps(checkpoint), file=sys.__stdout__, flush=True)
        output["active_seconds"] = monotonic() - started
        print("WAVE3_RESULT=" + json.dumps(output), file=sys.__stdout__)


if __name__ == "__main__":
    main()
