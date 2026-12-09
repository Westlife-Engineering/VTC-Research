"""Supervise resumable E006 shards on currently idle RTX 3090 pairs."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from benchmark import ASSETS, HERE, MODELS, SHARDS, slots, write_json

SELF = Path(__file__).resolve()
RUNNER = SELF.with_name("benchmark.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def nvidia(fields, query="gpu"):
    return subprocess.check_output(
        ["nvidia-smi", f"--query-{query}={fields}", "--format=csv,noheader,nounits"], text=True
    ).strip().splitlines()


def idle_gpus(reserved, allowed=None):
    busy = {line.split(",")[0].strip() for line in nvidia("gpu_uuid,pid", "compute-apps")}
    free = []
    for line in nvidia("uuid,name,memory.used,utilization.gpu"):
        uuid, name, memory, load = (value.strip() for value in line.split(","))
        if "RTX 3090" in name and int(memory) < 64 and load == "0" and uuid not in busy | reserved and (allowed is None or uuid in allowed):
            free.append(uuid)
    return free


def attempts(job):
    return sorted(job.glob("attempt-*"))


def heartbeat(root, stage, active, pending, blocked=None):
    progress = {}
    for path in sorted((root / "jobs").glob("*/predictions.sqlite3")):
        with sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=1) as db:
            try:
                counts = db.execute("SELECT task, COUNT(*) FROM predictions GROUP BY task").fetchall()
            except sqlite3.OperationalError:
                counts = []
        progress[path.parent.name] = dict(counts)
    downloads = {}
    for arm, model in MODELS.items():
        blobs = ASSETS / "cache" / "hf-hub" / ("models--" + model.replace("/", "--")) / "blobs"
        downloads[arm] = {
            "ready": (root / "download" / f"{arm}.ready").exists(),
            "failed": (root / "download" / f"{arm}.failed").exists(),
            "bytes": sum(file.stat().st_size for file in list(blobs.glob("*")) if file.is_file()),
        }
    write_json(root / "heartbeat.json", dict(time=now(), stage=stage, active=active, pending=pending,
                                           committed=progress, downloads=downloads, blocked=blocked))


def worker(root, stage, arm, shard, pair, attempt):
    command = [sys.executable, "-u", str(RUNNER), str(root), "infer", stage, arm, str(shard), str(attempt)]
    start = time.monotonic()
    with (attempt.parent / "worker.lock").open("ab") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not set(pair).issubset(idle_gpus(set())):
            write_json(attempt / "finished.json", dict(time=now(), status=75, seconds=0))
            return
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(pair), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   FOURIER_MIN_FREE_MIB="18000", TQDM_DISABLE="1", PYTHONUNBUFFERED="1",
                   TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
        write_json(attempt / "worker.json", dict(pid=os.getpid(), time=now(), command=command, cards=pair,
                                               env={k: env[k] for k in ("CUDA_VISIBLE_DEVICES", "FOURIER_MIN_FREE_MIB",
                                                                        "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS")}))
        (attempt / "code.sha256").write_text(
            subprocess.check_output(["sha256sum", str(RUNNER), str(SELF),
                                     *map(str, sorted((HERE.parent / "E002-llava-fourier-budget-sweep").glob("*.py")))],
                                    text=True)
        )
        with (attempt / "worker.log").open("ab") as log:
            status = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        write_json(attempt / "finished.json", dict(time=now(), status=status, seconds=time.monotonic() - start))


def running(job):
    with (job / "worker.lock").open("ab") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def cards_for_dispatch(root, reserved, pending):
    path = root / "handoff.json"
    if not path.is_file():
        return idle_gpus(reserved)
    config = json.loads(path.read_text())
    allowed = set(config["allowed_cards"])
    cards = idle_gpus(reserved, allowed)
    ready = {arm for arm in MODELS if (root / "download" / f"{arm}.ready").exists()}
    sessions = config["temporary_sessions"]
    if ready == set(MODELS):
        handoff = [(arm, session) for arm in ready for session in sessions[arm]]
    elif len(cards) < 2:
        # Give the first verified arm a pair for smoke while the other downloads.
        waiting = {arm for arm, _, _, _ in pending} & ready
        handoff = [(arm, session) for arm in waiting for session in sessions[arm][:2]]
    else:
        handoff = []
    for arm, session in handoff:
        result = subprocess.run(["tmux", "kill-session", "-t", f"={session}"],
                                stderr=subprocess.DEVNULL)
        if result.returncode == 0:
            print(now(), "handed off", session, arm, flush=True)
    return idle_gpus(reserved, allowed) if handoff else cards


def supervise(root, stages=tuple(SHARDS)):
    processes = {}
    with (root / "dispatch.lock").open("ab") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stage in stages:
            n_shards = SHARDS[stage]
            accepted = root / f"{stage}-acceptance.json"
            if accepted.exists():
                if not json.loads(accepted.read_text())["passed"]:
                    heartbeat(root, stage, {}, [], "验收未通过")
                    return 2
                continue
            print(now(), "enter", stage, flush=True)
            while True:
                active = {}
                pending = []
                hard_failures = []
                for shard in range(n_shards):
                    for arm in MODELS:
                        job = slots(root, stage, arm, shard)
                        job.mkdir(parents=True, exist_ok=True)
                        history = attempts(job)
                        if history:
                            last = history[-1]
                            done = last / "finished.json"
                            if done.exists() and json.loads(done.read_text())["status"] == 0:
                                continue
                            if running(job) or (last in processes and processes[last].poll() is None):
                                launch = json.loads((last / "dispatch.json").read_text())
                                active[job.name] = dict(attempt=last.name, **launch)
                                continue
                            statuses = [json.loads((entry / "finished.json").read_text())["status"]
                                        if (entry / "finished.json").exists() else None for entry in history]
                            if sum(status != 75 for status in statuses) >= 3:
                                hard_failures.append(job.name)
                                continue
                        if (root / "download" / f"{arm}.failed").exists() and not (root / "download" / f"{arm}.ready").exists():
                            hard_failures.append(f"{arm}: download")
                        pending.append((arm, shard, job, len(history) + 1))

                if not active and not pending and not hard_failures:
                    receipt = root / f"{stage}-acceptance.log"
                    with receipt.open("ab") as log:
                        subprocess.run([sys.executable, "-u", str(RUNNER), str(root), "accept", stage],
                                       stdout=log, stderr=subprocess.STDOUT, check=True)
                    if not json.loads(accepted.read_text())["passed"]:
                        heartbeat(root, stage, {}, [], "验收未通过")
                        print(now(), stage, "acceptance failed", flush=True)
                        return 2
                    print(now(), stage, "accepted", flush=True)
                    break

                if not active and hard_failures and all(
                    arm + ": download" in hard_failures
                    for arm, _, _, _ in pending
                ):
                    heartbeat(root, stage, {}, [job.name for _, _, job, _ in pending], hard_failures)
                    print(now(), "blocked", hard_failures, flush=True)
                    return 1

                reserved = {uuid for entry in active.values() for uuid in entry["cards"]}
                cards = cards_for_dispatch(root, reserved, pending)
                if stage == "gqa" and active:
                    # The dense arm is slower. Start its remaining shards as pairs are released.
                    pending.sort(key=lambda entry: entry[0] != "vanilla")
                waiting = []
                for arm, shard, job, index in pending:
                    if len(cards) < 2 or not (root / "download" / f"{arm}.ready").exists():
                        waiting.append(job.name)
                        continue
                    pair, cards = cards[:2], cards[2:]
                    attempt = job / f"attempt-{index:04d}"
                    attempt.mkdir()
                    launch = dict(time=now(), cards=pair)
                    write_json(attempt / "dispatch.json", launch)
                    active[job.name] = dict(attempt=attempt.name, **launch)
                    with (attempt / "dispatch.log").open("ab") as log:
                        processes[attempt] = subprocess.Popen(
                            [sys.executable, "-u", str(SELF), str(root), "worker", stage, arm, str(shard),
                             ",".join(pair), str(attempt)], stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    print(now(), "assigned", job.name, pair, attempt.name, flush=True)
                heartbeat(root, stage, active, waiting, hard_failures or None)
                time.sleep(10)
        heartbeat(root, "complete", {}, [])
        return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    monitor = commands.add_parser("monitor")
    monitor.add_argument("--stage", action="append", choices=SHARDS)
    run = commands.add_parser("worker")
    run.add_argument("stage", choices=SHARDS)
    run.add_argument("arm", choices=MODELS)
    run.add_argument("shard", type=int)
    run.add_argument("pair")
    run.add_argument("attempt", type=Path)
    args = parser.parse_args()
    if args.command == "worker":
        worker(args.root, args.stage, args.arm, args.shard, args.pair.split(","), args.attempt)
    else:
        raise SystemExit(supervise(args.root, args.stage or tuple(SHARDS)))
