"""Only synthetic offline unit tests replace the production Docker executor."""
import json
import os
import subprocess
import sys

import pytest

from harness import aggregate


@pytest.fixture(autouse=True)
def synthetic_executor(monkeypatch):
    def execute(runner, payload):
        return subprocess.run([sys.executable, '-I', '-c', runner],
                              input=json.dumps(payload), capture_output=True, text=True,
                              env={'PATH': os.defpath}, timeout=30)
    monkeypatch.setattr(aggregate, '_execute', execute)
