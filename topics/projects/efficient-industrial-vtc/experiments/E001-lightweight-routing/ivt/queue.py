"""Run already authorized tasks on idle devices, preserving unsuccessful runs and attempts."""
import argparse
import concurrent.futures
from collections import deque
import fcntl
import json
import os
from pathlib import Path
import threading
import time

from .job import launch, new_id
from .interruption import receipt
from .spec import RUNS, command, put, read, stable


def lineage(tasks):
    """Resolve health retries even when a matrix is partitioned across physical devices."""
    parents = {}
    for tag, spec in tasks.items():
        if "~" not in tag:
            continue
        root, label = tag.split("~")
        old = read(RUNS/"matrix"/(label + ".parents.json"))[tag]
        assert set(old) == set(spec[5:])
        for length, jobs in old.items():
            for job in jobs:
                launch_request = read(RUNS/"jobs"/job/"request.json")
                assert launch_request["tag"].split("~")[0] == root
                assert [launch_request["mode"], *launch_request["args"][:4]] == spec[:5]
                assert length in launch_request["args"][4:]
                exit_status = read(receipt(RUNS/"jobs"/job))
                if exit_status["rc"] == 0:
                    health = read(RUNS/"jobs"/job/("health-"+length+".json"))
                    assert not health["clean"], "refusing to replace a healthy observation"
        parents[tag] = old
    return parents


def latest(history):
    heads = {jobs[-1] for jobs in history.values() if jobs}
    return next(iter(heads)) if len(heads) == 1 else None


def run(gpus, tasks, prior, name, retries=1):
    """Consume a finite queue. Score-independent retry on a fresh process after a failed job."""
    for tag in prior:
        if tag in tasks:
            raise ValueError(f"refusing to duplicate prior success {tag}")
    history = lineage(tasks)
    directory = RUNS / "waves" / new_id()
    directory.mkdir(parents=True)
    log = directory / "events.jsonl"
    put(directory / "requests.json", dict(name=name, gpus=gpus, tasks=tasks, prior=prior,
                                         queue_git=command("git","rev-parse","HEAD"), health_ancestors=history))
    print("WAVE", name, directory.name, len(tasks), flush=True)
    todo = deque((tag, latest(history.get(tag, {})), 0) for tag in tasks)
    lock = threading.Lock()
    completed, failures = {}, {}

    def record(event):
        with log.open("a") as f:
            f.write(stable(dict(**event, at=time.time())) + "\n")

    def worker(gpu):
        with (RUNS / f"gpu-{gpu}.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            while True:
                with lock:
                    if not todo:
                        break
                    tag, parent, attempt = todo.popleft()
                    mode, *args = tasks[tag]
                    record(dict(tag=tag, gpu=gpu, phase="start", retry=attempt))
                try:
                    job, rc = launch(gpu, mode, args, parent, tag)
                except RuntimeError as exc:
                    with lock:
                        record(dict(tag=tag, gpu=gpu, phase="unavailable", why=str(exc)))
                        todo.appendleft((tag, parent, attempt))
                    print("RELEASE", gpu, str(exc), flush=True)
                    break
                with lock:
                    record(dict(tag=tag, gpu=gpu, phase="exit", job=job, rc=rc))
                    if rc == 0:
                        completed[tag] = job
                    elif attempt < retries:
                        todo.append((tag, job, attempt + 1))
                    else:
                        failures[tag] = job
                        if len(failures) >= 2 and not completed:
                            # Common early failure. Preserve the evidence for diagnosis.
                            break
                if rc and not completed:
                    break
                # Let the last process leave the driver's activity sampling window.
                # A new job must still pass the full NVML admission test.
                time.sleep(2.0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(worker, gpus))
    put(directory / "result.json", dict(complete=completed, failed=failures, pending=list(todo)))
    if failures or todo or len(completed) != len(tasks):
        raise RuntimeError("incomplete jobs, inspect recorded events")
    return directory


def successful(name):
    out = {}
    for p in sorted((RUNS / "waves").glob("*/requests.json")):
        if read(p)["name"] != name:
            continue
        log = p.parent / "events.jsonl"
        if not log.exists():
            continue
        for line in log.read_text().splitlines():
            r = json.loads(line)
            if r.get("phase") == "exit" and r["rc"] == 0:
                assert r["tag"] not in out
                out[r["tag"]] = r["job"]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--range", dest="interval", nargs=2, type=int)
    parser.add_argument("--retries", type=int, default=1)
    a = parser.parse_args()
    devices = list(map(int, a.gpus.split(",")))
    assert len(set(devices)) == len(devices)
    if a.name == "mmad":
        from .quality import SHARDS
        count = range(*a.interval) if a.interval else range(SHARDS)
        requests = {f"mmad-{i:03d}": ["quality", str(i)] for i in count}
    else:
        requests = read(a.tasks)
    old = successful(a.name)
    requests = {k: v for k, v in requests.items() if k not in old}
    run(devices, requests, old, a.name, a.retries)
