"""Minimal GEPA interface over an injected, synchronous bound-rollout callback."""

import hashlib
from typing import Callable

from gepa.core.adapter import EvaluationBatch
from optimize.bound_rollout import BoundRollout


class StirrupGEPAAdapter:
    propose_new_texts = None

    def __init__(self, rollout: Callable[[str, str], BoundRollout]):
        self.rollout = rollout

    def evaluate(self, batch, candidate, capture_traces=False):
        instruction = candidate['instruction']
        expected_hash = hashlib.sha256(instruction.encode('utf-8')).hexdigest()
        records = []
        for item in batch:
            sid = str(item['scenario_id'])
            record = self.rollout(sid, instruction)
            if record.scenario_id != sid or record.instruction_sha256 != expected_hash:
                raise ValueError('Rollout ID or instruction hash mismatch')
            records.append(record)
        return EvaluationBatch(
            outputs=[{'scenario_id': record.scenario_id, 'score': record.score} for record in records],
            scores=[record.score for record in records],
            trajectories=records if capture_traces else None,
        )

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        if components_to_update != ['instruction'] or eval_batch.trajectories is None:
            raise ValueError('Instruction reflection requires captured bound rollouts')
        return {'instruction': [record.training_feedback() for record in eval_batch.trajectories]}
