"""Separate receipts for an observed queue interruption. Never synthesize exits."""
from __future__ import annotations

from datetime import datetime
import json
import time

from .spec import RUNS, put, read, sha


def receipt(folder):
    normal, stopped = folder / "exit.json", folder / "interrupted.json"
    if not stopped.exists():
        return normal
    assert not normal.exists(), folder
    info = read(stopped)
    assert info["rc"] is None and info["supervisor_rc"] != 0 and info["run_id"] == folder.name
    return stopped


def record(wave, jobs, stopped_by, supervisor_rc):
    """Call only after confirming the supervisor and the assigned workers have exited.

    stopped_by is the timestamp of the first confirmed absence. It is an upper
    bound, not a measured end time. Original wave events and job files are kept.
    """
    assert __debug__ and supervisor_rc and jobs and len(jobs) == len(set(jobs))
    folder = RUNS / "waves" / wave
    assert not (folder / "result.json").exists() and not (folder / "interrupted.json").exists()
    checked = datetime.fromisoformat(stopped_by)
    assert checked.tzinfo is not None
    bound = checked.timestamp()
    assert bound <= time.time()
    req = read(folder / "requests.json")
    log = folder / "events.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    open_jobs = {}
    for e in events:
        assert e["at"] <= bound
        if e["phase"] == "start":
            assert e["gpu"] not in open_jobs
            open_jobs[e["gpu"]] = e
        else:
            assert e["tag"] == open_jobs.pop(e["gpu"])["tag"]
    payload = {}
    for job in jobs:
        root = RUNS / "jobs" / job
        spec = read(root / "request.json")
        event = open_jobs.pop(spec["index"])
        assert event["at"] <= spec["start"] < bound
        assert event["tag"] == spec["tag"] and spec["run_id"] == job
        assert req["tasks"][event["tag"]] == [spec["mode"], *spec["args"]]
        assert not receipt(root).exists()
        files = [p for p in root.rglob("*") if p.is_file()]
        last = max(p.stat().st_mtime for p in files)
        assert last <= bound
        payload[job] = dict(run_id=job, wave=wave, supervisor_rc=supervisor_rc, rc=None,
                            stopped_by=bound, last_file_mtime=last, bytes=sum(p.stat().st_size for p in files),
                            files={p.name:[p.stat().st_size, sha(p)] for p in files if p.parent == root})
    assert not open_jobs
    for job, item in payload.items():
        put(RUNS / "jobs" / job / "interrupted.json", item)
    put(folder / "interrupted.json", dict(wave=wave, supervisor_rc=supervisor_rc, stopped_by=bound,
        requests_sha256=sha(folder/"requests.json"), events_sha256=sha(log),
        jobs={job:sha(receipt(RUNS / "jobs" / job)) for job in jobs}))


def wave_state(folder, req, events):
    """Return the queue result, or an explicitly incomplete reconstruction."""
    proof = folder / "interrupted.json"
    if not proof.is_file():
        return read(folder / "result.json"), []
    assert not (folder / "result.json").exists()
    info = read(proof)
    assert info["wave"] == folder.name and info["events_sha256"] == sha(folder / "events.jsonl")
    assert info["requests_sha256"] == sha(folder / "requests.json") and info["jobs"]
    complete, failed, interrupted = {}, {}, []
    for e in events:
        if e["phase"] == "exit":
            (complete if e["rc"] == 0 else failed)[e["tag"]] = e["job"]
    for job, checksum in info["jobs"].items():
        root = RUNS / "jobs" / job
        report = receipt(root)
        assert report.name == "interrupted.json" and sha(report) == checksum
        data = read(report)
        assert data["wave"] == folder.name and data["stopped_by"] == info["stopped_by"]
        assert data["supervisor_rc"] == info["supervisor_rc"]
        spec = read(root / "request.json")
        interrupted.append(dict(job=job, phase="interrupted", tag=spec["tag"], gpu=spec["index"],
                                at=data["stopped_by"], rc=None))
    attempted = set(complete) | set(failed) | {r["tag"] for r in interrupted}
    return dict(complete=complete, failed=failed, pending=[[k] for k in req["tasks"] if k not in attempted],
                supervisor_rc=info["supervisor_rc"]), interrupted
