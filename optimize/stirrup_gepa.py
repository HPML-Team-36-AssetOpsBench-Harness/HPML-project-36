"""Compare the stock Stirrup prompt and a GEPA candidate on a fixed split.

The rollout executable runs the isolated, code-enabled agent for one scenario.
Its stdin contains only the question and prompt. Its stdout is the final answer.
The caller prepares a dedicated CouchDB before starting this program.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from statistics import mean

import gepa
from evaluation.scorers.static_json import evaluate_static_json
from gepa.core.adapter import EvaluationBatch, GEPAAdapter


class StirrupAdapter(GEPAAdapter):
    def __init__(self, args):
        self.args = args

    def evaluate(self, batch, candidate, capture_traces=False):
        outputs, scores = [], []
        digest = hashlib.sha256(candidate["instructions"].encode()).hexdigest()
        saved = self.args.out / "rollouts" / digest
        saved.mkdir(parents=True, exist_ok=True)
        for scenario_id in batch:
            checkpoint = saved / f"{scenario_id}.json"
            if checkpoint.exists():
                row = json.loads(checkpoint.read_text())
                outputs.append(row)
                scores.append(row["key_accuracy"])
                continue
            folder = self.args.scenarios / f"scenario_{scenario_id}"
            # The job creates a fresh database for each rollout and selects its port.
            subprocess.run([self.args.prepare, str(scenario_id)], check=True)
            request = dict(question=(folder / "question.txt").read_text(encoding="utf-8-sig"),
                           prompt=candidate["instructions"])
            reply = subprocess.run([self.args.rollout], input=json.dumps(request),
                                   text=True, stdout=subprocess.PIPE, check=True)
            gold = (folder / "groundtruth.txt").read_text(encoding="utf-8-sig")
            response = json.loads(reply.stdout)
            score = evaluate_static_json(gold, response["answer"])
            row = dict(id=scenario_id, key_accuracy=score.partial_exact_match_accuracy,
                       strict=score.strict_exact_match_accuracy, tool_calls=response["tool_calls"])
            pending = checkpoint.with_suffix(".tmp")
            pending.write_text(json.dumps(row))
            pending.replace(checkpoint)
            outputs.append(row)
            scores.append(score.partial_exact_match_accuracy)
        return EvaluationBatch(outputs=outputs, scores=scores,
                               trajectories=outputs if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        return {"instructions": [{"Feedback": f"Exact answer-key accuracy: {row['key_accuracy']}; "
                                  f"whole-answer accuracy: {row['strict']}. "
                                  f"Tool call counts: {row['tool_calls']}."}
                                 for row in eval_batch.trajectories]}


def main():
    from agent._prompts import AGENT_SYSTEM_PROMPT

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scenarios", "split", "prepare", "rollout", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--reflection-model", required=True)
    parser.add_argument("--budget", type=int, default=64)
    args = parser.parse_args()
    split = json.loads(args.split.read_text())
    ids = [n for part in ("train", "val", "test") for n in split[part]]
    if len(ids) != len(set(ids)) or set(ids) != set(range(1, 66)) - {62}:
        parser.error("expected disjoint partitions covering the 64 available scenarios")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    adapter = StirrupAdapter(args)
    seed = {"instructions": AGENT_SYSTEM_PROMPT}
    result = gepa.optimize(seed, split["train"], split["val"], adapter=adapter,
                           reflection_lm=args.reflection_model, max_metric_calls=args.budget,
                           seed=0, run_dir=str(args.out / "gepa"))
    rows = {}
    for name, candidate in [("baseline", seed), ("optimized", result.best_candidate)]:
        rows[name] = adapter.evaluate(split["test"], candidate).outputs
    summary = {name: {key: mean(r[key] for r in arm) for key in ("key_accuracy", "strict")}
               for name, arm in rows.items()}
    (args.out / "test.json").write_text(json.dumps(dict(summary=summary, rows=rows), indent=2))


if __name__ == "__main__":
    main()
