"""Single local E003 handover lock, free-space accounting and rescue for orphan workers.

Only the controller invokes the operator-provided start/stop script. Workers and this
watcher share one on-disk lease. Detached workers survive a launcher crash and keep
an inherited shared flock until the last child exits.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess as sp
import sys
import time

if not __debug__:
    raise RuntimeError("E003 requires active assertions")

E = Path(__file__).resolve().parent
ROOT = E.parents[4]
R = Path(os.environ["R"])
HOME = Path.home()
HOLD = HOME / "llava_latency_benchmark"
SCRIPT = HOLD / "benchmark.sh"
SESSION = "llava_latency_benchmark"
FLOOR = 15_000_000_000
RESERVE = 2_000_000_000   # benchmark, logs and spill contingency, beyond registered job peaks
GPU_SCRIPT_SHA = '1c2372fe000326643fea773274e527ca3c6faf1b0d95f18780f63b413f01abc7'
def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda: f.read(4 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def packed(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                      ensure_ascii=False).encode()


def digest(value):
    return hashlib.sha256(packed(value)).hexdigest()


def get(path):
    return json.loads(Path(path).read_bytes())


def put(path, data, *, new=False):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}"
    with tmp.open("xb") as out:
        out.write(packed(data) + b"\n")
        out.flush()
        os.fsync(out.fileno())
    if new:
        os.link(tmp, path)
        tmp.unlink()
    else:
        os.replace(tmp, path)


def append(path, obj):
    with Path(path).open("ab", buffering=0) as f:
        f.write(packed(obj) + b"\n")


def event(name, **info):
    record = dict(utc=now(), pid=os.getpid(), event=name, **info)
    append(R / "logs/events.jsonl", record)
    if name != "heartbeat":
        print(packed(record).decode(), flush=True)


@contextmanager
def lock(name, wait=False, shared=False):
    with (R / "locks" / (name + ".lock")).open("a+") as handle:
        mode = (fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        fcntl.flock(handle, mode | (0 if wait else fcntl.LOCK_NB))
        yield handle


def occupied(name):
    try:
        with lock(name):
            return False
    except BlockingIOError:
        return True


def disks(peak=0, *, enforce=False):
    if peak is None or type(peak) is not int or peak < 0:
        raise ValueError("unbounded reservation")
    cpu = 0
    for idx in (R/"analyses").glob("*.json"):
        task=get(idx)
        if task["status"]=="running":
            size=get(R/"runs"/task["run_id"]/"study.json")["config"]["reserve_bytes"]
            if type(size) is not int or size<=0:
                raise ValueError("unbounded CPU reservation")
            cpu+=size
    roots = [E, R, Path(os.environ['TMPDIR']), Path(os.environ['XDG_CACHE_HOME']), HOLD]
    roots.extend(Path(os.environ[k]) for k in ("TEMP","TMP","HF_HOME","CUDA_CACHE_PATH","TRITON_CACHE_DIR","TORCH_HOME")
                 if k in os.environ)
    devices = {}
    for root in roots:
        path = root.resolve()
        while not path.is_dir():
            path = path.parent
        dev = str(path.stat().st_dev)
        if dev not in devices:
            free = shutil.disk_usage(path).free
            devices[dev] = dict(path=str(path), free=free, cpu=cpu, projected=free-RESERVE-peak-cpu)
    if enforce and any(d["projected"] < FLOOR for d in devices.values()):
        raise OSError(f"disk floor {FLOOR} breached including reserve={RESERVE}, job={peak}: {devices}")
    return devices


def cmd(*args, **kw):
    return sp.check_output(args, text=True, timeout=kw.pop("timeout", 15), **kw).strip()


def smi():
    rows = cmd("nvidia-smi","--query-gpu=index,uuid,name,memory.free,memory.used,utilization.gpu,temperature.gpu,power.draw",
               "--format=csv,noheader,nounits").splitlines()
    cards = {}
    for line in rows:
        idx, u, model, free, used, busy, temp, power = [v.strip() for v in line.split(",")]
        if "3090" not in model:
            raise RuntimeError("unexpected gpu " + model)
        cards[u] = dict(index=int(idx), uuid=u, free=int(free), used=int(used),
                        util=float(busy), temp=float(temp), watts=float(power), pids=[])
    apps = cmd("nvidia-smi","--query-compute-apps=gpu_uuid,pid","--format=csv,noheader,nounits")
    for line in apps.splitlines():
        u, pid = line.split(",")
        cards[u.strip()]["pids"].append(int(pid.strip()))
    if not cards:
        raise RuntimeError("empty device enumeration")
    return list(cards.values())


def holding():
    return sp.run(["tmux", "has-session", "-t", "="+SESSION], stderr=sp.DEVNULL,
                  timeout=5).returncode == 0


def hold_processes():
    # Read-only enumeration of this user's exact benchmark workers, including waiters.
    live = []
    for d in Path("/proc").glob("[0-9]*"):
        try:
            if d.stat().st_uid != os.getuid():
                continue
            a = (d/"cmdline").read_bytes().decode(errors="replace").split("\0")
            if (str(SCRIPT) in a and ("card" in a or "run" in a)) or (
                    any(t.endswith("/measure.py") for t in a) and
                    any(t.startswith(str(HOLD)+"/gpu") for t in a)):
                live.append(int(d.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            pass
    return sorted(live)


def environment_ok():
    return (socket.gethostname()=="gpu41" and R == HOME / "vtc-runs/fourier-anomaly-detection/E003-recursive-routing"
            and ROOT == HOME / "VTC-Research-fad-e003" and SCRIPT.is_file()
            and sha(SCRIPT) == GPU_SCRIPT_SHA)


def switch(action):
    assert environment_ok() and action in ("start", "stop")
    with lock("switch", wait=True) as gate:
        env = dict(os.environ)
        for k in ("GPUS","REPEATS","PYTHONPATH","CUDA_VISIBLE_DEVICES","IVT_RUNS","IVT_OLD","E","R","WORK"):
            env.pop(k, None)
        before = holding()
        if action == "stop":
            if not occupied("scheduler") or not occupied("watcher") or not occupied("workers"):
                raise RuntimeError("unleased handover")
            put(R/"state/handover.json", dict(status="dispatching", utc=now(), pid=os.getpid()))
        # The stop subprocess must retain the lock if its launcher dies. Never
        # transfer the FD to a long-running tmux session on start.
        fds = (gate.fileno(),) if action == "stop" else ()
        result = cmd("bash", str(SCRIPT), action, env=env, timeout=45, cwd=HOLD,pass_fds=fds)
        end = time.monotonic()+25
        while True:
            session, processes = holding(), hold_processes()
            if (action=="start" and session and processes) or (action=="stop" and not session and not processes):
                break
            if time.monotonic() >= end:
                raise RuntimeError(f"handover {action} did not complete: {session} {processes}")
            time.sleep(.3)
        record = dict(status="holding" if session else "released", utc=now(), pid=os.getpid(),
                      previous=before, processes=processes, output=result)
        put(R/"state/handover.json",record)
        event("handover", action=action, **{k:v for k,v in record.items() if k not in ("pid","utc")})


def ensure_hold():
    if not holding() or not hold_processes():
        switch("start")
    if not holding() or not hold_processes():
        raise RuntimeError("failed to restore occupancy")


def watchcheck(last_check):
    scheduler = occupied("scheduler")
    jobs = occupied("workers")
    if not scheduler and not jobs and (not holding() or not hold_processes()):
        # Re-acquire both locks before intervention. A new dispatch wins the race safely.
        try:
            with lock("scheduler"), lock("workers"):
                ensure_hold()
                event("orphan-restored")
        except BlockingIOError:
            pass
    if time.monotonic() - last_check >= 30:
        reserve = 0
        active = R/"state/active.json"
        if (scheduler or jobs) and active.exists():
            reserve = int(get(active).get("reserve_bytes",0))
        usage = disks(reserve)
        session = holding()
        cards = smi()
        record = dict(utc=now(), time=time.time(), watcher=os.getpid(), scheduler=scheduler, jobs=jobs,
                      holding=session, pids=hold_processes(), disks=usage, reserved=reserve, cards=cards)
        put(R/"state/watch.json", record)
        append(R/"logs/watch.jsonl", record)
        if min(d["projected"] for d in usage.values()) < FLOOR:
            event("space-pause",disks=usage)
        if session and not scheduler and not jobs:
            failed = [f.name for f in HOLD.glob("gpu*.giveup")]
            free = [g["index"] for g in cards if not g["pids"] and not (HOLD/f"gpu{g['index']}.pgid").exists()]
            if not record["pids"] or failed or free:
                event("occupancy-check",giveup=failed,idle=free)
        last_check = time.monotonic()
    return last_check


def watch():
    assert environment_ok()
    with lock("watcher"):
        event("watch-start")
        last = -100.
        while not (R/"state/finish-watcher").exists():
            try:
                last = watchcheck(last)
            except Exception as exc:
                event("watch-error",error=repr(exc))
                time.sleep(3)
            time.sleep(1)
        if not occupied("scheduler") and not occupied("workers"):
            ensure_hold()
        event("watch-end")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("op",choices=["watch","status"])
    op = args.parse_args().op
    if op == "watch":
        watch()
    else:
        print(dict(verified=environment_ok(), holding=holding(),workers=hold_processes(),
                   locks={k:occupied(k) for k in ("scheduler","workers","watcher")},disks=disks()))
