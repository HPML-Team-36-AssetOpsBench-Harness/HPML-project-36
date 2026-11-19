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

from common.paths import assetopsbench_dir, assetopsbench_env, assetopsbench_python, out_dir
from evaluation.scenario import data_dir, load_scenario

# Fields kept per work order. The model sees only `text`; the rest is for code.
KEEP = ("wonum", "description", "assetnum", "location", "status", "worktype", "wopriority")

_LOCK = threading.Lock()

_FETCH = r"""
import asyncio, json, sys
from agent.plan_execute.executor import _call_tool
raw = asyncio.run(_call_tool("wo-mcp-server", "list_workorders", {"page_size": 0}))
sys.stdout.write("\n@@WO@@" + raw)
"""

_READ_MANIFEST = r"""
import asyncio, json, sys
from couchdb import loader
from couchdb.init_data import _resolve_manifest
from servers.wo.models import WorkOrderItem
from servers.wo.workorders import list_workorders

manifest, root = _resolve_manifest(sys.argv[1])
key = "workorder"
cfg = loader.collection_config(key)
transform = loader._transform_for(key)
docs = [loader._normalise(doc, key, cfg, transform)
        for doc in loader._collect_docs(key, manifest[key], cfg, root)]
ids = {doc.get("_id") for doc in docs}
if None in ids or len(ids) != len(docs):
    raise ValueError("read-only workorder source requires unique document IDs")

class Snapshot:
    async def find(self, selector, limit):
        return [doc for doc in sorted(docs, key=lambda doc: doc["_id"])
                if all(doc.get(k) == v for k, v in selector.items())][:limit]

result = asyncio.run(list_workorders(Snapshot(), page_size=0))
rows = [WorkOrderItem.model_validate(doc).model_dump(mode="json") for doc in result["data"]["workorders"]]
sys.stdout.write("\n@@WO@@" + json.dumps({"work_orders": rows, "total": result["data"]["totalCount"]}))
"""


def _cache_path(manifest_text: str, read_only: bool = False):
    text = "read-only:" + manifest_text if read_only else manifest_text
    key = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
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
    python = assetopsbench_python()
    _run([*python, "src/couchdb/init_data.py", "--reset-only"])
    _run([*python, "src/couchdb/init_data.py", str(scenario_id)])
    return _parse_records(_run([*python, "-c", _FETCH]).stdout)


def _parse_records(out: str) -> list[dict]:
    payload = json.loads(out.rsplit("@@WO@@", 1)[1])
    rows = payload["work_orders"]
    if len(rows) != payload["total"]:
        raise RuntimeError(f"got {len(rows)} work orders, tool reports {payload['total']}")
    return [{k: r.get(k) for k in KEEP} for r in rows]


def load_records(scenario_id: str, fetch=fetch_from_mcp) -> list[dict]:
    manifest_text = load_scenario(scenario_id).manifest_text
    read_only = fetch is fetch_from_mcp and os.environ.get("HARNESS_RECORD_SOURCE") == "manifest"
    path = _cache_path(manifest_text, read_only) if read_only else _cache_path(manifest_text)
    with _LOCK:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        rows = (_parse_records(_run([*assetopsbench_python(), "-c", _READ_MANIFEST, scenario_id]).stdout)
                if read_only else fetch(scenario_id))
        if not rows or not all(r.get("wonum") for r in rows):
            raise RuntimeError("work orders missing or without wonum")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows), encoding="utf-8")
        os.replace(tmp, path)
        return rows
