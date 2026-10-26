"""Baseline + GEPA on FailureSensorIQ, following the paper's four-step protocol.

1. Score the unoptimized ChainOfThought program on test.
2. Optimize its instruction with GEPA on train/val.
3. Score the optimized program on the same test set.
4. Append a summary (scores, time, tokens per phase) to results.jsonl.

Smoke test (10 questions per split, tiny budget):
    uv run python -m fsiq.run_gepa --task-model tokenrouter/openai/gpt-5.4-mini \
        --reflection-model tokenrouter/openai/gpt-5.4-mini --limit 10 --max-metric-calls 30 --threads 2
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import dspy
from dotenv import load_dotenv

from fsiq import data

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "results.jsonl"
RUNS_DIR = ROOT / "runs"


# Signature, grading and feedback text are copied from the authors' notebook
# (anonymous.4open.science/r/GEPAxFailureSensorIQ-2CA8) so results are comparable.


class GenerateResponse(dspy.Signature):
    """Solve the problem and provide the answer in the correct format."""

    question: str = dspy.InputField(desc="The MCQA question about failure modes for industrial assets.")
    options: str = dspy.InputField(desc="Lettered answer choices, one per line.")
    reasoning: str = dspy.OutputField(desc="Step-by-step reasoning referencing FMEA knowledge.")
    answer: str = dspy.OutputField(desc="Correct letter(s), e.g. 'D' or 'A,C'.")


# ── Grading: the answer must be exactly letters like "D" or "A,C"; anything else scores 0 ──

_ANSWER = re.compile(r"^[A-E](,[A-E])*$")


def normalize_answer(answer) -> str | None:
    text = str(answer).strip().upper()
    if not _ANSWER.match(text):
        return None
    return ",".join(sorted(set(text.split(","))))


def accuracy(gold, pred, trace=None) -> float:
    return float(normalize_answer(pred.answer) == gold.answer)


def make_gepa_metric(score_only: bool):
    """score_only=True matches the authors' notebook, whose feedback metric returns a bare
    score, so GEPA's reflector sees only "This trajectory got a score of 0." and never
    the correct answer."""

    def gepa_metric(gold, pred, trace=None, pred_name=None, pred_trace=None, program_trace=None):
        score = accuracy(gold, pred)
        if score_only:
            return score
        if normalize_answer(pred.answer) is None:
            feedback = (
                "The final answer must be one of the options (A-E or combinations like A,C). "
                f"You responded with '{pred.answer}', which couldn't be parsed as a valid option. "
                "Please ensure your answer is a valid option without any additional text or formatting. "
                f"The correct answer is '{gold.answer}'."
            )
        elif score:
            feedback = f"Your answer is correct. The correct answer is '{gold.answer}'."
        else:
            feedback = f"Your answer is incorrect. The correct answer is '{gold.answer}'."
        return dspy.Prediction(score=score, feedback=feedback)

    return gepa_metric


# ── Models and cost metering ──

_METER_LOCK = threading.Lock()


class MeteredLM(dspy.LM):
    """dspy.LM that keeps running call and token totals."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = self.input_tokens = self.output_tokens = 0

    def update_history(self, entry):
        usage = entry.get("usage") or {}
        with _METER_LOCK:
            self.calls += 1
            self.input_tokens += usage.get("prompt_tokens") or 0
            self.output_tokens += usage.get("completion_tokens") or 0
        super().update_history(entry)


def make_lm(model_id: str, **kwargs) -> MeteredLM:
    """`tokenrouter/<model>` goes through TokenRouter; anything else is a LiteLLM
    model string, e.g. `ollama_chat/granite4:micro` for a local Ollama model."""
    if model_id.startswith("tokenrouter/"):
        kwargs |= {"api_base": os.environ["TOKENROUTER_BASE_URL"], "api_key": os.environ["TOKENROUTER_API_KEY"]}
        model_id = "openai/" + model_id.removeprefix("tokenrouter/")
    # No cache, so reruns are real reruns rather than replays of earlier responses.
    # Retries back off on rate limits (TokenRouter allows 15 requests/minute).
    return MeteredLM(model_id, cache=False, num_retries=10, **kwargs)


class Meter:
    """Wall-clock time and per-model token deltas for each phase of a run."""

    def __init__(self, **lms: MeteredLM):
        self.lms = lms
        self.phases: dict[str, dict] = {}

    @contextmanager
    def phase(self, name: str):
        before = {k: (lm.calls, lm.input_tokens, lm.output_tokens) for k, lm in self.lms.items()}
        start = time.perf_counter()
        yield
        record: dict = {"seconds": round(time.perf_counter() - start, 1)}
        for k, lm in self.lms.items():
            calls, inp, out = before[k]
            record[k] = {
                "calls": lm.calls - calls,
                "input_tokens": lm.input_tokens - inp,
                "output_tokens": lm.output_tokens - out,
            }
        self.phases[name] = record


# ── Run ──


def _examples(split: str, limit: int | None) -> list[dspy.Example]:
    rows = data.read_split(split)
    if limit:
        rows = random.Random(0).sample(rows, min(limit, len(rows)))
    return [
        dspy.Example(question=r["question"], options=r["options"], answer=r["answer"]).with_inputs("question", "options")
        for r in rows
    ]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task-model", required=True, help="model answering the questions")
    p.add_argument("--reflection-model", required=True, help="model that rewrites the prompt")
    p.add_argument("--budget", choices=["light", "medium", "heavy"], default="light")
    p.add_argument("--max-metric-calls", type=int, help="explicit GEPA budget; overrides --budget")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=32000, help="paper setting; reasoning models need >= 16000")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, help="subsample each split to this many questions")
    p.add_argument("--score-only", action="store_true", help="give GEPA no text feedback, as the authors' notebook does")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    load_dotenv(ROOT / ".env")
    if not (data.DATA_DIR / "train.jsonl").exists():
        data.main()
    train, val, test = (_examples(s, args.limit) for s in ("train", "val", "test"))

    task_lm = make_lm(args.task_model, temperature=args.temperature, max_tokens=args.max_tokens)
    reflection_lm = make_lm(args.reflection_model, temperature=1.0, max_tokens=32000)
    dspy.configure(lm=task_lm)
    meter = Meter(task=task_lm, reflection=reflection_lm)

    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{re.sub(r'[^A-Za-z0-9.-]+', '-', args.task_model)}_s{args.seed}"
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True)

    program = dspy.ChainOfThought(GenerateResponse)
    evaluate = dspy.Evaluate(
        devset=test, metric=accuracy, num_threads=args.threads, display_progress=True, max_errors=len(test)
    )
    optimizer = dspy.GEPA(
        metric=make_gepa_metric(args.score_only),
        auto=None if args.max_metric_calls else args.budget,
        max_metric_calls=args.max_metric_calls,
        reflection_lm=reflection_lm,
        num_threads=args.threads,
        seed=args.seed,
        log_dir=str(run_dir / "gepa"),
        track_stats=True,
    )

    with meter.phase("baseline"):
        base_score = evaluate(program).score
    with meter.phase("gepa"):
        optimized = optimizer.compile(program, trainset=train, valset=val)
    with meter.phase("final"):
        gepa_score = evaluate(optimized).score
    optimized.save(str(run_dir / "program.json"))

    record = {
        "run_id": run_id,
        "task_model": args.task_model,
        "reflection_model": args.reflection_model,
        "budget": args.max_metric_calls or args.budget,
        "temperature": args.temperature,
        "seed": args.seed,
        "score_only": args.score_only,
        "n": {"train": len(train), "val": len(val), "test": len(test)},
        "base_score": base_score,
        "gepa_score": gepa_score,
        "delta_pp": round(gepa_score - base_score, 2),
        "delta_rel_pct": round((gepa_score - base_score) / base_score * 100, 2) if base_score else None,
        "instruction": optimized.predict.signature.instructions,
        "phases": meter.phases,
    }
    (run_dir / "result.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    with RESULTS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(json.dumps({k: record[k] for k in ("base_score", "gepa_score", "delta_pp", "phases")}, indent=2))
    print(f"\nOptimized instruction:\n{record['instruction']}")


if __name__ == "__main__":
    main()
