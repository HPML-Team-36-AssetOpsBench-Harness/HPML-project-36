"""Fetch a scenario's work orders through the same MCP tool stirrup uses.

CouchDB holds one scenario's data at a time, so loading is serialized and cached by
manifest: scenarios with the same manifest see the same records. The cache lives in
HARNESS_OUT_DIR, outside the repo.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading

from common.paths import assetopsbench_dir, assetopsbench_env, out_dir
from evaluation.scenario import data_dir, load_scenario

# Fields kept per work order. The model sees only `text`; the rest is for code.
KEEP = ("wonum", "description", "assetnum", "location", "status", "worktype", "wopriority")

_LOCK = threading.Lock()

_FETCH = r"""
import asyncio, json, sys, os
from agent.plan_execute.executor import _make_stdio_params
from mcp import ClientSession
from mcp.client.stdio import stdio_client

async def fetch():
    env = {k: v for k, v in os.environ.items() if k.startswith(('COUCHDB_', 'WO_', 'FAILURE_CODE_'))
           or k in ('PATH', 'PYTHONPATH', 'HOME')}
    env['AOB_READONLY'] = '1'
    async with stdio_client(_make_stdio_params('wo-mcp-server', env=env)) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool('list_workorders', {'page_size': 0})
            if result.isError:
                raise RuntimeError('MCP work-order call failed')
            if result.structuredContent is not None:
                return result.structuredContent
            return json.loads('\n'.join(getattr(c, 'text', '') for c in result.content))
sys.stdout.write('\n@@WO@@' + json.dumps(asyncio.run(fetch())))
"""


def _cache_path(manifest_text: str):
    key = hashlib.sha1(manifest_text.encode("utf-8")).hexdigest()[:16]
    path = out_dir() / "cache"
    path.mkdir(exist_ok=True)
    return path / f"records_{key}.json"


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    env = assetopsbench_env()
    env["SCENARIOS_DATA_DIR"] = str(data_dir())
    proc = subprocess.run(cmd, cwd=assetopsbench_dir(), env=env, capture_output=True, text=True,
                          encoding="utf-8", timeout=600, **kw)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:5])} failed: {proc.stderr[-2000:]}")
    return proc


def fetch_from_mcp(scenario_id: str) -> list[dict]:
    """Load the scenario's data into CouchDB and list every work order via MCP."""
    _run(["uv", "run", "--quiet", "python", "src/couchdb/init_data.py", str(scenario_id), "--reset"])
    out = _run(["uv", "run", "--quiet", "python", "-c", _FETCH]).stdout
    payload = json.loads(out.rsplit("@@WO@@", 1)[1])
    rows = parse_workorders(payload)
    return [{k: r.get(k) for k in KEEP} for r in rows]


def parse_workorders(payload: dict) -> list[dict]:
    """Accept the pinned fork's envelope or the teammate's older flat schema."""
    if not isinstance(payload, dict) or payload.get("success") is False:
        raise RuntimeError("work-order tool reported failure")
    body = payload.get("result", payload.get("data", payload))
    if not isinstance(body, dict):
        raise ValueError("invalid work-order response")
    rows = body.get("workorders", body.get("work_orders"))
    total = body.get("totalCount", body.get("total"))
    if not isinstance(rows, list) or not rows or not isinstance(total, int) or isinstance(total, bool):
        raise ValueError("missing work-order rows or total")
    if len(rows) != total:
        raise RuntimeError(f"got {len(rows)} work orders, tool reports {total}")
    if not all(isinstance(row, dict) and row.get("wonum") for row in rows):
        raise ValueError("work-order ID missing")
    if len({row["wonum"] for row in rows}) != total:
        raise ValueError("work-order IDs are not unique")
    return rows


def load_records(scenario_id: str, fetch=fetch_from_mcp) -> list[dict]:
    manifest_text = load_scenario(scenario_id).manifest_text
    path = _cache_path(manifest_text)
    with _LOCK:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        rows = fetch(scenario_id)
        if not rows or not all(r.get("wonum") for r in rows):
            raise RuntimeError("work orders missing or without wonum")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows), encoding="utf-8")
        os.replace(tmp, path)
        return rows
