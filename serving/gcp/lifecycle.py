"""Provisioning and terminal actions shared by the serving experiment launcher."""

import argparse
from collections.abc import Callable


def add_provisioning_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provisioning-model", choices=("SPOT", "STANDARD"), default="SPOT")


def provisioning_flags(model: str) -> list[str]:
    if model == "SPOT":
        return ["--provisioning-model=SPOT", "--instance-termination-action=STOP"]
    if model == "STANDARD":
        return ["--provisioning-model=STANDARD"]
    raise ValueError(f"unknown provisioning model: {model}")


def preserve_until_complete(
    run: Callable[[], None], stop_and_preserve: Callable[[], None], cleanup: Callable[[], None]
) -> None:
    """Keep the stopped VM and its boot disk for a resume when the run raises."""
    try:
        run()
    except BaseException:
        stop_and_preserve()
        raise
    else:
        cleanup()
