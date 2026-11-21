"""Final evaluation on the test split (plan step 5). Run once per setup, after every
choice has been made on training and validation; nothing is tuned afterwards.

Takes the same options as harness/run.py and adds `--split test`:

    uv run python -m evaluation.run_final --program label_once --explore-rounds 2 --repeats 2 \
        --task-model anthropic/claude-sonnet-5 --scheme-examples --tag-check --baseline-model claude-opus-5 \
        --name final_sonnet_scheme --threads 4 --max-tokens 32000

Log the run in docs/exposure-log.md: the scorer reads the test answers.
"""

from __future__ import annotations

import sys

from evaluation.scenario import final_evaluation
from harness import run


def main() -> None:
    if "--split" in sys.argv:
        raise SystemExit("run_final always uses the test split; drop --split")
    sys.argv += ["--split", "test"]
    with final_evaluation():
        run.main()


if __name__ == "__main__":
    main()
