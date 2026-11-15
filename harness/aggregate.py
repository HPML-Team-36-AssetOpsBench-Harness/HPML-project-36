"""Check and run the aggregation code the model writes.

The code is checked statically, then run in a separate isolated Python process with a
timeout. It gets the rows as JSON on stdin and must define aggregate(rows).
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import uuid

from common.budget import DEADLINE
import time

ALLOWED_IMPORTS = {"json", "math", "collections", "re", "statistics", "itertools"}
BANNED_NAMES = {"open", "eval", "exec", "__import__", "compile", "globals", "locals", "input",
                "breakpoint", "getattr", "setattr", "delattr", "vars", "exit", "quit"}
TIMEOUT_S = 30

_RUNNER = r"""
import json, sys
payload = json.loads(sys.stdin.read())
scope = {}
exec(payload["code"], scope)
if "aggregate" not in scope:
    raise SystemExit("aggregation code does not define aggregate(rows)")
result = scope["aggregate"](payload["rows"])
sys.stdout.write("\n@@RESULT@@" + json.dumps(result, default=str))
"""


class AggregationError(Exception):
    pass


_FENCE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n(.*?)\n?\s*```\s*$", re.S)


def clean_code(code: str) -> str:
    """Models often wrap code in a markdown fence; keep only what is inside it."""
    code = (code or "").strip()
    m = _FENCE.match(code)
    return m.group(1) if m else code


_EXPLORE_RUNNER = r"""
import json, sys, traceback
payload = json.loads(sys.stdin.read())
try:
    exec(payload["code"], {"rows": payload["rows"], **payload.get("extra", {})})
except Exception:
    print("ERROR: " + traceback.format_exc(limit=1).strip().splitlines()[-1])
"""
EXPLORE_MAX_CHARS = 4000


def docker_command(name: str, runner: str) -> list[str]:
    return ['docker', 'run', '--rm', '--name', name, '--network', 'none', '--read-only',
            '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges', '--memory', '512m',
            '--cpus', '1', '--pids-limit', '64', '-i',
            os.environ.get('HPML_CODE_IMAGE', 'assetops-code'), 'python3', '-I', '-c', runner]


def _execute(runner: str, payload: dict):
    """No host mounts, host credentials, network, or ground truth in generated-code execution."""
    timeout = float(TIMEOUT_S)
    if DEADLINE.get() is not None:
        timeout = min(timeout, DEADLINE.get() - time.monotonic())
    if timeout <= 0:
        raise subprocess.TimeoutExpired('scenario deadline', 0)
    name = 'hpml-aggregate-' + uuid.uuid4().hex[:16]
    try:
        return subprocess.run(docker_command(name, runner), input=json.dumps(payload),
                              capture_output=True, text=True, encoding='utf-8', timeout=timeout)
    finally:
        subprocess.run(['docker', 'rm', '-f', name], capture_output=True, timeout=10)


def run_explore(code: str, rows: list[dict], max_chars: int = EXPLORE_MAX_CHARS, extra: dict | None = None) -> str:
    """Run exploration code with `rows` (and any `extra` variables, e.g. `counted`)
    predefined and return what it printed (truncated). Errors are returned as text so the
    model can see them."""
    code = clean_code(code)
    try:
        check_code(code, require_aggregate=False)
    except AggregationError as exc:
        return f"ERROR: {exc}"
    try:
        proc = _execute(_EXPLORE_RUNNER, {"code": code, "rows": rows, "extra": extra or {}})
    except subprocess.TimeoutExpired:
        return f"ERROR: timed out after {TIMEOUT_S}s"
    out = proc.stdout or proc.stderr.strip()[-500:]
    if len(out) > max_chars:
        out = out[:max_chars] + f"\n... [truncated, {len(out) - max_chars} more characters]"
    return out or "(no output)"


def check_code(code: str, require_aggregate: bool = True) -> None:
    """Raise AggregationError if the code imports or calls anything outside the allow-list."""
    try:
        tree = ast.parse(clean_code(code))
    except SyntaxError as exc:
        raise AggregationError(f"syntax error: {exc}") from exc
    defines = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name.split(".")[0] not in ALLOWED_IMPORTS]
            if bad:
                raise AggregationError(f"import not allowed: {bad}")
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                raise AggregationError(f"import not allowed: {node.module}")
        elif isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id.startswith('__')):
            raise AggregationError(f"name not allowed: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise AggregationError(f"attribute not allowed: {node.attr}")
        elif isinstance(node, ast.FunctionDef) and node.name == "aggregate":
            defines = True
    if require_aggregate and not defines:
        raise AggregationError("code does not define aggregate(rows)")


def run_code(code: str, rows: list[dict]) -> dict:
    """Run aggregate(rows). Returns {'answer': ..., 'counted_ids': [...]}."""
    code = clean_code(code)
    check_code(code)
    try:
        proc = _execute(_RUNNER, {"code": code, "rows": rows})
    except subprocess.TimeoutExpired as exc:
        raise AggregationError(f"aggregation timed out after {TIMEOUT_S}s") from exc
    if proc.returncode != 0 or "@@RESULT@@" not in proc.stdout:
        raise AggregationError(f"aggregation failed: {proc.stderr.strip()[-1500:]}")
    result = json.loads(proc.stdout.rsplit("@@RESULT@@", 1)[1])
    if not isinstance(result, dict) or "answer" not in result:
        raise AggregationError("aggregate(rows) must return a dict with 'answer' and 'counted_ids'")
    ids = result.get("counted_ids") or []
    if not isinstance(ids, list):
        raise AggregationError("'counted_ids' must be a list")
    known = {r["id"] for r in rows}
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise AggregationError(f"'counted_ids' has ids that are not rows: {unknown[:5]}")
    return {"answer": result["answer"], "counted_ids": list(dict.fromkeys(ids))}


def answer_text(answer) -> str:
    """The final answer as text: numbers and strings as-is, structures as JSON."""
    if isinstance(answer, str):
        return answer.strip()
    if isinstance(answer, float) and answer.is_integer():
        return str(int(answer))
    if isinstance(answer, (int, float)):
        return str(answer)
    return json.dumps(answer)
