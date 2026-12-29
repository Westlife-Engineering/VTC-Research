"""GPU41 dispatcher for the E002 discovery batches and existing per-card holds."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import threading
import time
from zoneinfo import ZoneInfo

from .config import EXP, run_dir
from .runlog import now, write_json

HOME = Path.home()
BENCH = HOME / "llava_latency_benchmark"
BENCH_SCRIPT = str(BENCH / "benchmark.sh")
OLD_HOLD = str(HOME / "VTC-Research-routing-E007/topics/projects/industrial-visual-routing/experiments/"
               "E007-native-resolution-routing/tools/hold/hold.py")
MEASURE = str(HOME / "VTC-Research/topics/projects/fourier-backbone-landscape/experiments/"
              "E002-llava-fourier-budget-sweep/measure.py")
MIN_DISK = 32_000_000_000
STOP = threading.Event()


def query(*args):
    result = subprocess.run(["nvidia-smi", *args], check=True, stdout=subprocess.PIPE, text=True, timeout=15)
    return [line.split(", ") for line in result.stdout.splitlines() if line]


def snapshot():
    cards = {int(i): (uid, int(free)) for i, uid, free in
             query("--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits")}
    processes = {uid: [] for uid, _ in cards.values()}
    for uid, pid in query("--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"):
        processes[uid].append(int(pid))
    return {i: (uid, free, processes[uid]) for i, (uid, free) in cards.items()}


def process(pid):
    """Return argv, parent, state and the kernel start time only for our own processes."""
    base = Path(f"/proc/{pid}")
    try:
        if base.stat().st_uid != os.getuid():
            return None
        fields = (base / "stat").read_text().rsplit(")", 1)[1].split()
        args = (base / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
        return args, int(fields[1]), fields[0], fields[19]
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def parent(card, uid):
    try:
        pid = int((BENCH / f"gpu{card}.pgid").read_text())
    except (FileNotFoundError, ValueError):
        return None
    info = process(pid)
    if info and info[0] == ["bash", BENCH_SCRIPT, "card", str(card), uid]:
        return pid, info[3]
    return None


def is_child(pid, card, parent_pid):
    info = process(pid)
    return bool(info and info[1] == parent_pid and MEASURE in info[0]
                and any(arg.startswith(str(BENCH / f"gpu{card}") + "/run-") for arg in info[0]))


def is_old_hold(pid, card, uid):
    info = process(pid)
    if not info or OLD_HOLD not in info[0]:
        return False
    try:
        env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return False
    return f"CUDA_VISIBLE_DEVICES={card}".encode() in env or f"CUDA_VISIBLE_DEVICES={uid}".encode() in env


def eligible(card):
    return card != 4 or datetime.now(ZoneInfo("Asia/Shanghai")).hour >= 7


def note(run, event, **fields):
    row = dict(time=now(), event=event, **fields)
    print(json.dumps(row, sort_keys=True), flush=True)
    with (run / "logs" / "gpu-dispatch.jsonl").open("a") as stream:
        stream.write(json.dumps(row, sort_keys=True) + "\n")


def ensure_parent(card, uid):
    if existing := parent(card, uid):
        return existing
    # The supervisor is already running. Reserve only this card's worker slot if it has none.
    marker = BENCH / f"gpu{card}.pgid"
    try:
        fd = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return None
    with os.fdopen(fd, "w") as stream:
        child = subprocess.Popen(["bash", BENCH_SCRIPT, "card", str(card), uid],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL, start_new_session=True)
        stream.write(f"{child.pid}\n")
    for _ in range(10):
        if existing := parent(card, uid):
            return existing
        time.sleep(0.05)
    return None


class HeldGPU:
    def __init__(self, root, card, state):
        self.root, self.card = root, card
        self.uid, _, apps = state
        self.lock = (HOME / ".cache/vtc-gpu-locks/gpu41" / f"{self.uid}.lock").open("a")
        self.worker = None
        self.replacement = None
        self.recovery = self.root / "logs" / f"gpu-{card}-restore.json"
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if len(apps) > 1:
                raise BlockingIOError("multiple compute processes")
            incumbent = parent(card, self.uid)
            was_old = bool(apps and is_old_hold(apps[0], card, self.uid))
            was_bench = bool(apps and incumbent and is_child(apps[0], card, incumbent[0]))
            if apps and not (was_old or was_bench):
                raise BlockingIOError("unverified GPU process")
            # The benchmark controller resumes automatically when this task releases the card.
            # For a timer-based E007 holder, prepare a per-card benchmark replacement first.
            if not incumbent:
                incumbent = ensure_parent(card, self.uid)
            if not incumbent:
                raise BlockingIOError("benchmark worker changing")
            _, _, current = snapshot()[card]
            if current != apps:
                raise BlockingIOError("card changed during takeover")
            if parent(card, self.uid) != incumbent:
                raise BlockingIOError("benchmark worker changed")
            self.worker = incumbent
            write_json(self.recovery, dict(card=card, uuid=self.uid, pid=incumbent[0], start=incumbent[1]))
            os.kill(incumbent[0], signal.SIGSTOP)
            for _ in range(40):
                info = process(incumbent[0])
                if info and info[2] == "T":
                    break
                time.sleep(0.025)
            else:
                raise BlockingIOError("benchmark worker did not stop")
            _, _, current = snapshot()[card]
            if current != apps:
                raise BlockingIOError("card changed before signal")
            if apps:
                pid = apps[0]
                if not (is_child(pid, card, incumbent[0]) or is_old_hold(pid, card, self.uid)):
                    raise BlockingIOError("incumbent identity changed before signal")
                os.kill(pid, signal.SIGTERM)
            self.replacement = "e007-timer-to-benchmark" if was_old else "benchmark"
            end = time.monotonic() + 30
            while not STOP.is_set() and time.monotonic() < end:
                _, free, current = snapshot()[card]
                if not current and free >= 20_500:
                    note(root, "acquired", card=card, uuid=self.uid, previous=apps,
                         benchmark_pid=incumbent[0], restored_as=self.replacement)
                    return
                if set(current) - set(apps):
                    break
                STOP.wait(0.25)
            raise BlockingIOError("memory did not clear")
        except BaseException:
            self.restore()
            raise

    def restore(self):
        try:
            if self.worker:
                if parent(self.card, self.uid) == self.worker:
                    os.kill(self.worker[0], signal.SIGCONT)
                end = time.monotonic() + 120
                while time.monotonic() < end:
                    try:
                        _, _, apps = snapshot()[self.card]
                    except (subprocess.SubprocessError, OSError):
                        time.sleep(1)
                        continue
                    incumbent = parent(self.card, self.uid)
                    if incumbent and len(apps) == 1 and is_child(apps[0], self.card, incumbent[0]):
                        note(self.root, "restored", card=self.card, uuid=self.uid, pid=apps[0],
                             benchmark_pid=incumbent[0])
                        self.recovery.unlink(missing_ok=True)
                        return
                    time.sleep(1)
                note(self.root, "restore-unverified", card=self.card, uuid=self.uid)
        finally:
            self.lock.close()


def gpu_job(lease, job, stage):
    folder = Path(job["run"])
    dest = folder / "logs" / stage
    dest.mkdir(parents=True, exist_ok=True)
    attempt = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    result = dest / f"{job['name']}.json"
    env = dict(os.environ, E002_RUN=str(folder), CUDA_VISIBLE_DEVICES=str(lease.card))
    commands = job["commands"]
    try:
        start = time.time()
        note(lease.root, "job-start", card=lease.card, stage=stage, name=job["name"], attempt=attempt)
        records = []
        for index, cmd in enumerate(commands):
            if STOP.is_set() or shutil.disk_usage(folder).free < MIN_DISK:
                break
            logfile = dest / f"{job['name']}-{attempt}-{index:02}.log"
            argv = ["bash", "-c", 'source "$1/env.sh"; shift; exec "$E002_PY" -B -u -m "$@"',
                    "e002", str(EXP), *cmd]
            begin = time.time()
            with logfile.open("x") as stream:
                child = subprocess.Popen(argv, env=env, cwd=EXP, stdout=stream, stderr=subprocess.STDOUT,
                                         start_new_session=True)
                peak = 0
                while child.poll() is None:
                    if STOP.is_set() or shutil.disk_usage(folder).free <= 30_000_000_000:
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            child.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                        break
                    try:
                        sample = query("-i", str(lease.card), "--query-compute-apps=pid,used_memory",
                                       "--format=csv,noheader,nounits")
                        peak = max([peak, *(int(mib) for pid, mib in sample if int(pid) == child.pid)])
                    except (subprocess.SubprocessError, ValueError):
                        pass
                    STOP.wait(2)
            rc = child.wait()
            records.append(dict(command=cmd, argv=argv, log=str(logfile), start=begin, end=time.time(), code=rc,
                                peak_mib=peak, gpu=lease.card, uuid=lease.uid, pid=child.pid))
            write_json(dest / f"{job['name']}-{attempt}.json", records)
            if rc:
                break
        passed = len(records) == len(commands) and all(row["code"] == 0 for row in records)
        write_json(result, dict(passed=passed, attempt=attempt, commands=records, start=start,
                                end=time.time(), gpu=lease.card, uuid=lease.uid))
        note(lease.root, "job-end", card=lease.card, stage=stage, name=job["name"], passed=passed)
    finally:
        lease.restore()


def monitor(run):
    last = None
    while not STOP.is_set():
        try:
            uid, free, pids = snapshot()[0]
            incumbent = parent(0, uid)
            view = ("hold" if incumbent and len(pids) == 1 and is_child(pids[0], 0, incumbent[0])
                    else ("busy" if pids else "free"))
            if (view, pids) != last:
                note(run, "gpu0-monitor", state=view, pids=pids, free_mib=free)
                last = view, pids
            if view == "free":
                lock_path = HOME / ".cache/vtc-gpu-locks/gpu41" / f"{uid}.lock"
                with lock_path.open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        if not snapshot()[0][2]:
                            ensure_parent(0, uid)
                    except BlockingIOError:
                        pass
        except (subprocess.SubprocessError, OSError) as error:
            note(run, "gpu0-monitor-error", error=str(error))
        STOP.wait(3)


def dispatch(root, spec):
    from concurrent.futures import ThreadPoolExecutor

    stage = spec["stage"]
    pending = []
    for job in spec["jobs"]:
        result = Path(job["run"]) / "logs" / stage / f"{job['name']}.json"
        if not (result.exists() and json.loads(result.read_text())["passed"]):
            pending.append(job)
    active = {}
    rejected = set()
    with ThreadPoolExecutor(max_workers=8) as pool:
        while (pending or active) and not STOP.is_set():
            for card, future in list(active.items()):
                if future.done():
                    active.pop(card)
                    future.result()
            if shutil.disk_usage(root).free < MIN_DISK:
                raise RuntimeError("Free disk is below the dispatch margin")
            snap = snapshot() if pending else {}
            for card, state in snap.items():
                if not pending or STOP.is_set():
                    break
                if card in active or not eligible(card) or (card == 4 and not state[2]):
                    continue
                try:
                    lease = HeldGPU(root, card, state)
                except BlockingIOError as error:
                    key = card, tuple(state[2]), str(error)
                    if key not in rejected:
                        note(root, "deferred", card=card, pids=state[2], reason=str(error))
                        rejected.add(key)
                    continue
                job = pending.pop(0)
                active[card] = pool.submit(gpu_job, lease, job, stage)
            if pending or active:
                STOP.wait(2)
    failed = [job["name"] for job in spec["jobs"]
              if not (marker := Path(job["run"]) / "logs" / stage / f"{job['name']}.json").exists()
              or not json.loads(marker.read_text())["passed"]]
    note(root, "wave-end", stage=stage, failed=failed)
    if list((root / "logs").glob("gpu-*-restore.json")):
        raise SystemExit("At least one GPU restoration has not been verified")
    if failed:
        raise SystemExit(1)


def verify_restoration(root):
    """Recover a paused controller after an interrupted dispatcher and verify incumbents."""
    cards = {row["card"] for line in (root / "logs" / "gpu-dispatch.jsonl").read_text().splitlines()
             if (row := json.loads(line))["event"] == "acquired"}
    recoveries = {row["card"]: (file, row) for file in (root / "logs").glob("gpu-*-restore.json")
                  if (row := json.loads(file.read_text()))}
    state = {}
    for card in sorted(cards | set(recoveries)):
        uid, _, apps = snapshot()[card]
        incumbent = parent(card, uid)
        if card in recoveries:
            file, recovery = recoveries[card]
            if recovery["uuid"] != uid:
                raise ValueError(f"GPU {card} UUID differs from recovery record")
            if incumbent == (recovery["pid"], recovery["start"]):
                lock_path = HOME / ".cache/vtc-gpu-locks/gpu41" / f"{uid}.lock"
                with lock_path.open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    os.kill(incumbent[0], signal.SIGCONT)
            until = time.monotonic() + 120
            while time.monotonic() < until:
                _, _, apps = snapshot()[card]
                incumbent = parent(card, uid)
                if incumbent and len(apps) == 1 and is_child(apps[0], card, incumbent[0]):
                    file.unlink()
                    break
                time.sleep(1)
        verified = bool(incumbent and len(apps) == 1 and is_child(apps[0], card, incumbent[0]))
        state[card] = dict(uuid=uid, benchmark_pid=incumbent[0] if incumbent else None,
                           compute_pids=apps, verified=verified)
        note(root, "restore-audit", card=card, **state[card])
    write_json(root / "logs" / "gpu-restore-audit.json", dict(checked_at=now(), cards=state))
    if not all(item["verified"] for item in state.values()):
        raise SystemExit("Some acquired GPUs do not currently show verified placeholder compute")


def main():
    tool = argparse.ArgumentParser(description=__doc__)
    tool.add_argument("spec", type=Path, nargs="?")
    tool.add_argument("--verify", action="store_true")
    args = tool.parse_args()
    if socket.gethostname() != "gpu41" or HOME.name != "zengzx":
        raise SystemExit("This dispatcher is restricted to the authorized GPU41 worktree")
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, lambda *_: STOP.set())
    root = run_dir()
    if args.spec or args.verify:
        with (root / "logs" / "dispatch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.verify:
                verify_restoration(root)
            else:
                dispatch(root, json.loads(args.spec.read_text()))
    else:
        monitor(root)


if __name__ == "__main__":
    main()
