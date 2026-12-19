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
from .spec import RUNS, put, read, stable


def run(gpus, tasks, prior, name, retries=1):
    """Consume a finite queue. Score-independent retry on a fresh process after a failed job."""
    directory = RUNS / "waves" / new_id()
    directory.mkdir(parents=True)
    log = directory / "events.jsonl"
    for tag in prior:
        if tag in tasks:
            raise ValueError(f"refusing to duplicate prior success {tag}")
    put(directory / "requests.json", dict(name=name, gpus=gpus, tasks=tasks, prior=prior))
    print("WAVE", name, directory.name, len(tasks), flush=True)
    todo = deque((tag, None, 0) for tag in tasks)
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
