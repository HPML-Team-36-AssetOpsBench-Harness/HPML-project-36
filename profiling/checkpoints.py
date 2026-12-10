"""Private, per-question checkpoints for an opt-in serving benchmark."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import TextIO


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: object) -> None:
    handle = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temp = Path(handle.name)
    try:
        with handle:
            json.dump(value, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        # Replace only after the handle is closed: Windows cannot rename an open file.
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def lock_file(handle: TextIO) -> None:
    """Hold an exclusive lock until the open file is closed."""
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise ValueError("could not lock file for writing; check for another active writer") from exc


def run_checkpointed(path: Path, params: dict, argv: list[str], *, resume: bool, preflight) -> None:
    from harness import run as harness

    if not resume:
        path.mkdir(mode=0o700)
    elif not path.is_dir():
        raise ValueError("resume requires an existing checkpoint run")
    with (path / "run.lock").open("a", encoding="utf-8") as lock:
        lock_file(lock)
        manifest = path / "serving_run.json"
        if resume:
            if not manifest.is_file() or read_json(manifest) != params:
                raise ValueError("resume configuration does not match the checkpoint manifest")
        else:
            atomic_json(manifest, params)

        records = path / "records"
        records.mkdir(mode=0o700, exist_ok=True)
        prior = {}
        for sid in params["ids"]:
            saved = records / f"{sid}.json"
            if saved.is_file():
                record = read_json(saved)
                if (record["scenario_id"], record["rep"]) != (sid, 0) or record.get("error_kind") == "exception":
                    raise ValueError(f"invalid checkpoint for scenario {sid}")
                prior[sid, 0] = record

        latest = path / "latest_session.json"
        if latest.is_file() and read_json(latest)["complete"]:
            raise ValueError("this run already has a finalized result")

        if len(prior) < len(params["ids"]):
            preflight()

        index = len(list(path.glob("session-[0-9]*")))
        session = path / f"session-{index:04d}"
        session.mkdir(mode=0o700)
        session_file = session / "session.json"
        session_meta = {
            "pending": len(params["ids"]) - len(prior), "resumed": resume, "client_timeouts": 0,
            "batch_start_required": True,
        }

        def verify_inputs(inputs: dict) -> None:
            fingerprints = path / "input_digests.json"
            if fingerprints.is_file():
                if read_json(fingerprints) != inputs:
                    raise ValueError("resume inputs differ from the original work orders, questions or scoring data")
            elif prior:
                raise ValueError("checkpoint records are missing their input fingerprints")
            else:
                atomic_json(fingerprints, inputs)
            atomic_json(session_file, session_meta)

        def save(record: dict) -> None:
            if count := record.get("client_timeouts"):
                session_meta["client_timeouts"] += count
                atomic_json(session_file, session_meta)
            if record.get("error_kind") != "exception":
                atomic_json(records / f"{record['scenario_id']}.json", record)

        session_argv = [*argv, "--name", f"{path.name}/{session.name}"]
        with (session / "harness.log").open("w", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
            harness.main(session_argv, on_complete=save, completed=prior, check_inputs=verify_inputs)

        atomic_json(latest, {"name": session.name,
                             "complete": all((records / f"{sid}.json").is_file() for sid in params["ids"])})


def nonnegative_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def active_timing(session: Path) -> dict | None:
    path = session / "batch_timing.json"
    if not path.is_file():
        return None
    timing = read_json(path)
    if not all(nonnegative_number(timing.get(key)) for key in ("seconds", "started_at", "ended_at")):
        return None
    if timing["ended_at"] < timing["started_at"]:
        return None
    start = session / "batch_start.json"
    if start.is_file() and read_json(start)["started_at"] != timing["started_at"]:
        return None
    return timing


def recover_metrics(path: Path, session_name: str, scrape: Path) -> None:
    """Store one idle VM loopback scrape before the exclusive engine is retired."""
    from profiling import vllm_metrics

    if not re.fullmatch(r"session-[0-9]{4,}", session_name) or not path.is_dir():
        raise ValueError("recovery requires an existing checkpoint run and session")
    with (path / "run.lock").open("a", encoding="utf-8") as lock:
        lock_file(lock)
        session = path / session_name
        target = session / "vllm_metrics.json"
        if target.is_file():
            return
        timing = active_timing(session)
        if not (session / "batch_start.json").is_file() or timing is None:
            raise ValueError("recovery requires durable session start and end records")
        before = read_json(session / "batch_start.json")["server"]
        if before is None:
            raise ValueError("session has no initial vLLM snapshot")
        captured_at = scrape.stat().st_mtime
        if captured_at < timing["ended_at"]:
            raise ValueError("loopback scrape predates the durable session end")
        after = before | {"time": captured_at, "metrics": vllm_metrics.parse(scrape.read_text(encoding="utf-8"))}
        metrics = vllm_metrics.terminal_diff(before, after)
        metrics["recovered_from_loopback"] = True
        atomic_json(target, metrics)


def measurement(path: Path) -> tuple[Path, dict, dict]:
    """Return the scored session, reliable single-session metrics, and run coverage metadata."""
    marker = path / "latest_session.json"
    if not marker.is_file():
        return path, {}, {}
    latest = path / read_json(marker)["name"]
    sessions = []
    for session in sorted(path.glob("session-[0-9]*")):
        marker = session / "session.json"
        if not marker.is_file():
            continue  # No work could start before the session marker was written.
        meta = read_json(marker)
        metrics = session / "vllm_metrics.json"
        sessions.append(meta | {
            "name": session.name,
            "started_work": bool(meta["pending"]) and (
                not meta.get("batch_start_required") or (session / "batch_start.json").is_file()
            ),
            "timing": active_timing(session),
            "vllm": read_json(metrics) if metrics.is_file() else None,
        })

    work = [session for session in sessions if session["started_work"]]
    if any(session["name"] > latest.name for session in work):
        raise ValueError(f"{path.name} has a newer interrupted session; resume before reporting")
    timed = [session["timing"] for session in work if session["timing"] is not None]
    seconds = sum(timing["seconds"] for timing in timed)
    engine = [session["vllm"] for session in work]
    measured_tokens = [metrics["generation_tokens"] for metrics in engine
                       if metrics and nonnegative_number(metrics.get("generation_tokens"))]
    server = engine[0] if len(engine) == len(measured_tokens) == 1 else {}
    coverage = {
        "resumed": any(session["resumed"] for session in sessions),
        "wall_clock_s": seconds if len(timed) == len(work) else None,
        "observed_wall_clock_s": seconds,
        "first_observed_start": min((timing["started_at"] for timing in timed), default=None),
        "engine_out_tokens": sum(measured_tokens) if engine and len(measured_tokens) == len(work) else None,
        "observed_engine_out_tokens": sum(measured_tokens) if measured_tokens else None,
        "sessions": sessions,
    }
    return latest, server, coverage
