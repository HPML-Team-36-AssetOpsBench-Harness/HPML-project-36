"""Pre-commit guard: refuse to commit private scenario data, trajectories, .env files,
API keys, or large files."""

from __future__ import annotations

import re
import subprocess
import sys

BLOCKED_PATHS = re.compile(
    r"(^|/)(scenario_data|scenarios?_private)(/|$)"
    r"|ground_?truth"
    r"|(^|/)manifest[^/]*$"
    r"|trajector"
    r"|(^|/)private-(completions|probe)-"
    r"|(^|/)\.env$",
    re.IGNORECASE,
)
SECRET = re.compile(r"sk-[A-Za-z0-9]{24,}")
MAX_BYTES = 2_000_000
ALLOW = {"uv.lock"}


def staged() -> list[str]:
    out = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"],
                         capture_output=True, text=True, check=True).stdout
    return [f for f in out.splitlines() if f]


def main() -> int:
    problems = []
    for f in staged():
        if f in ALLOW:
            continue
        if BLOCKED_PATHS.search(f):
            problems.append(f"{f}: looks like private data or a secrets file")
            continue
        blob = subprocess.run(["git", "show", f":{f}"], capture_output=True).stdout
        if len(blob) > MAX_BYTES:
            problems.append(f"{f}: {len(blob)} bytes; data files do not belong in this repo")
        if SECRET.search(blob.decode("utf-8", "ignore")):
            problems.append(f"{f}: contains what looks like an API key")
    if problems:
        print("Commit blocked:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
