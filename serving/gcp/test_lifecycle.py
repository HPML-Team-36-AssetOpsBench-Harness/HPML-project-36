import argparse

import pytest

from serving.gcp.lifecycle import add_provisioning_argument, preserve_until_complete, provisioning_flags


def test_provisioning_defaults_to_recoverable_spot():
    parser = argparse.ArgumentParser()
    add_provisioning_argument(parser)
    assert provisioning_flags(parser.parse_args([]).provisioning_model) == [
        "--provisioning-model=SPOT", "--instance-termination-action=STOP",
    ]
    assert provisioning_flags(parser.parse_args(["--provisioning-model", "STANDARD"]).provisioning_model) == [
        "--provisioning-model=STANDARD",
    ]


@pytest.mark.parametrize("interrupted", [False, True])
def test_cleanup_requires_completed_matrix(interrupted):
    actions = []

    def run():
        if interrupted:
            raise KeyboardInterrupt

    def lifecycle():
        preserve_until_complete(run, lambda: actions.append("preserve"), lambda: actions.append("delete"))

    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            lifecycle()
    else:
        lifecycle()
    assert actions == ["preserve" if interrupted else "delete"]
