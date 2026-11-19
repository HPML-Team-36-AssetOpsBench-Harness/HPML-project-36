"""Check and run the aggregation code the model writes.

The code is checked statically, then run in a separate isolated Python process with a
timeout. It gets the rows as JSON on stdin and must define aggregate(rows).
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys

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


def _fenced_blocks(text: str) -> list[str]:
    """Contents of markdown fences, line by line. A fence with a language tag (```python)
    always opens a block, even right after an unmatched closing fence."""
    blocks, cur = [], None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("```"):
            if cur is not None:
                blocks.append("\n".join(cur))
                cur = [] if s[3:].strip() else None
            else:
                cur = []
            continue
        if cur is not None:
            cur.append(line)
    if cur:
        blocks.append("\n".join(cur))
    return [b.strip() for b in blocks if b.strip()]


def _parsable_prefix(text: str) -> str:
    """The longest leading run of lines that parses as Python ('' if none)."""
    lines = text.splitlines()
    for end in range(len(lines), 0, -1):
        chunk = "\n".join(lines[:end])
        try:
            ast.parse(chunk)
            return chunk
        except SyntaxError:
            continue
    return ""


def _with_aggregate(code: str) -> str | None:
    """code if it defines aggregate(rows) with a return; if it defines exactly one such
    function under another name, alias it."""
    if not code.strip():
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.args.args
             and any(isinstance(x, ast.Return) and x.value is not None for x in ast.walk(n))]
    if any(f.name == "aggregate" for f in funcs):
        return code
    if len(funcs) == 1:
        return code + f"\n\naggregate = {funcs[0].name}\n"
    return None


def _script_to_function(code: str) -> str | None:
    """A top-level script over a global `rows` that ends by printing its result (the explore
    format) becomes aggregate(rows) returning what it printed."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    if not any(isinstance(n, ast.Name) and n.id == "rows" for n in ast.walk(tree)):
        return None
    body = list(tree.body)
    for i in range(len(body) - 1, -1, -1):
        n = body[i]
        if (isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Name)
                and n.value.func.id == "print" and n.value.args):
            body = body[:i] + [ast.Return(value=n.value.args[0])]
            break
    else:
        return None
    args = ast.arguments(posonlyargs=[], args=[ast.arg(arg="rows")], kwonlyargs=[], kw_defaults=[], defaults=[])
    fn = ast.FunctionDef(name="aggregate", args=args, body=body, decorator_list=[], returns=None, type_params=[])
    module = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(module)
    return ast.unparse(module)


def salvage_code(code: str) -> str | None:
    """Best-effort recovery of runnable code from a messy reply (small models): code sent as a
    JSON object with escaped newlines, several fenced versions, or prose before or after the
    code. Prefers the last complete version. Returns code that parses and defines
    aggregate(rows), or None."""
    text = (code or "").strip()
    if '"aggregation_code"' in text[:200]:
        try:
            text = str(json.loads(text)["aggregation_code"])
        except (ValueError, KeyError, TypeError):
            m = re.search(r'"aggregation_code"\s*:\s*(.*)', text, re.S)
            body = m.group(1).strip().rstrip("}").strip() if m else text
            body = body.strip('"').strip()
            try:
                text = body.encode("utf-8").decode("unicode_escape")
            except UnicodeDecodeError:
                text = body.replace("\\n", "\n").replace('\\"', '"')
            text = text.strip().strip('"').strip()
    blocks = _fenced_blocks(text)
    before_fence = text.split("```", 1)[0].strip()
    no_fences = "\n".join(l for l in text.splitlines() if not l.strip().startswith("```"))
    candidates = [*reversed(blocks), before_fence, text, no_fences]
    for candidate in candidates:  # first choice: a version that parses completely
        fixed = _with_aggregate(candidate)
        if fixed:
            return fixed
    for candidate in candidates:  # then: the longest parsable start of a version
        fixed = _with_aggregate(_parsable_prefix(candidate))
        if fixed:
            return fixed
    for candidate in candidates:  # last: a script over a global `rows` that prints its result
        fixed = _script_to_function(candidate) or _script_to_function(_parsable_prefix(candidate))
        if fixed:
            return fixed
    return None


_EXPLORE_RUNNER = r"""
import json, sys, traceback
payload = json.loads(sys.stdin.read())
try:
    exec(payload["code"], {"rows": payload["rows"], **payload.get("extra", {})})
except Exception:
    print("ERROR: " + traceback.format_exc(limit=1).strip().splitlines()[-1])
"""
EXPLORE_MAX_CHARS = 4000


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
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _EXPLORE_RUNNER],
            input=json.dumps({"code": code, "rows": rows, "extra": extra or {}}),
            capture_output=True, text=True, encoding="utf-8", timeout=TIMEOUT_S,
        )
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
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            raise AggregationError(f"name not allowed: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise AggregationError(f"attribute not allowed: {node.attr}")
        elif isinstance(node, ast.FunctionDef) and node.name == "aggregate":
            defines = True
    if require_aggregate and not defines:
        raise AggregationError("code does not define aggregate(rows)")


def run_code(code: str, rows: list[dict], lenient: bool = False) -> dict:
    """Run aggregate(rows). Returns {'answer': ..., 'counted_ids': [...]}. With lenient=True
    (small models), a bare return value is taken as the answer and bad counted_ids are dropped."""
    code = clean_code(code)
    check_code(code)
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER],
            input=json.dumps({"code": code, "rows": rows}),
            capture_output=True, text=True, encoding="utf-8", timeout=TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        raise AggregationError(f"aggregation timed out after {TIMEOUT_S}s") from exc
    except UnicodeDecodeError as exc:
        raise AggregationError("aggregation emitted invalid text") from exc
    # The runner writes one final JSON line. JSON escapes newlines inside strings.
    _, marker, payload = proc.stdout.rpartition("\n@@RESULT@@")
    if proc.returncode != 0 or not marker:
        raise AggregationError(f"aggregation failed: {proc.stderr.strip()[-1500:]}")
    try:
        result = json.loads(payload)
    except (ValueError, RecursionError) as exc:
        raise AggregationError("aggregation emitted invalid result JSON") from exc
    if lenient and isinstance(result, str):  # e.g. json.dumps({...}) returned instead of the dict
        try:
            result = json.loads(result)
        except RecursionError as exc:
            raise AggregationError("aggregation result exceeds JSON nesting limit") from exc
        except ValueError:
            pass
    if lenient and (not isinstance(result, dict) or "answer" not in result):
        result = {"answer": result}
    if lenient and result.get("answer") is None:
        raise AggregationError("aggregate(rows) returned no answer (None)")
    if not isinstance(result, dict) or "answer" not in result:
        raise AggregationError("aggregate(rows) must return a dict with 'answer' and 'counted_ids'")
    ids = result.get("counted_ids")
    complete = isinstance(ids, list)
    if not isinstance(ids, list):
        if not lenient:
            raise AggregationError("'counted_ids' must be a list")
        ids = []
    known = {r["id"] for r in rows}
    unknown = [i for i in ids if not isinstance(i, str) or i not in known]
    if unknown:
        if not lenient:
            raise AggregationError(f"'counted_ids' has ids that are not rows: {unknown[:5]}")
        complete = False
        ids = [i for i in ids if isinstance(i, str) and i in known]
    output = {"answer": result["answer"], "counted_ids": list(dict.fromkeys(ids))}
    if not complete:
        output["counted_ids_complete"] = False
    return output


def answer_text(answer) -> str:
    """The final answer as text: numbers and strings as-is, structures as JSON."""
    if isinstance(answer, str):
        return answer.strip()
    if isinstance(answer, float) and answer.is_integer():
        return str(int(answer))
    if isinstance(answer, (int, float)):
        return str(answer)
    return json.dumps(answer)
