"""Replace Stirrup's general instruction without changing its tool contracts.

Import and instantiate the returned runner inside the AssetOpsBench environment.
This module does not run the agent or invoke a model by itself.
"""

import hashlib
from pathlib import Path
import subprocess

BASELINE_COMMIT = '566b9296a02fee21817665933ea1e5332f1371cd'
BASELINE_PROMPT_SHA256 = 'a2fd8bf9afb56148e2e850458f2148545b5e5c7951d6824c85dbaca5fd09b4ca'


def injected_runner_class():
    """Build a runner subclass in the installed AssetOpsBench environment."""
    from agent.stirrup_agent import runner as upstream

    class PromptInjectedStirrupRunner(upstream.StirrupAgentRunner):
        def __init__(self, *args, instruction: str, **kwargs):
            super().__init__(*args, **kwargs)
            self.instruction = instruction

        @staticmethod
        def seed_instruction() -> str:
            # DSPy normalizes instruction whitespace; the original suffix is
            # restored separately when the full system prompt is constructed.
            return upstream.AGENT_SYSTEM_PROMPT.strip()

        def verify_baseline(self) -> None:
            """Reject a different checkout, prompt, or runner configuration."""
            if not self._code_enabled or self._code_backend != 'docker' or self._max_turns != 30:
                raise ValueError('Baseline requires code-enabled Docker and 30 turns')
            root = Path(upstream.__file__).resolve().parents[3]
            result = subprocess.run(
                ['git', '-C', str(root), 'rev-parse', 'HEAD'],
                capture_output=True, text=True, check=True,
            )
            if result.stdout.strip() != BASELINE_COMMIT:
                raise ValueError('AssetOpsBench checkout differs from baseline commit')
            dirty = subprocess.run(
                ['git', '-C', str(root), 'diff', '--quiet', 'HEAD', '--', 'src'],
                capture_output=True,
            )
            if dirty.returncode != 0:
                raise ValueError('AssetOpsBench tracked source differs from baseline commit')
            original = super()._build_system_prompt()
            if hashlib.sha256(original.encode('utf-8')).hexdigest() != BASELINE_PROMPT_SHA256:
                raise ValueError('Original system prompt differs from baseline hash')

        def _build_system_prompt(self) -> str:
            if not isinstance(self.instruction, str) or not self.instruction.strip():
                raise ValueError('instruction must be nonempty text')
            self.verify_baseline()
            original = super()._build_system_prompt()
            seed = self.seed_instruction()
            if not seed or not original.startswith(seed):
                raise ValueError('Unexpected upstream prompt layout; cannot inject safely')
            return self.instruction + original[len(seed):]

    return PromptInjectedStirrupRunner
