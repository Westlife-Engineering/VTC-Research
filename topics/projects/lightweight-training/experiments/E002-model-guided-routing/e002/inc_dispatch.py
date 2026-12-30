"""GPU41 E002 incremental waves. Deliberately accepts only verified per-card LLaVA holds.

Before dispatch, bind the cohort shards, source files and every job directory to this
new run. Unlike the historical deep queue, a successful worker can take the next
ready shard without relinquishing the lease. Failed or idle workers return it first.
"""
import argparse
import collections
import concurrent.futures
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import tarfile
import threading
import time

from . import deep_gpu as gpu,inc_hold_recover
from .config import EXP, run_dir, digest
from .runlog import now, write_json

DEADLINE = dt.datetime(2026, 12, 30, 5, 39, tzinfo=dt.timezone.utc).timestamp()
LOG_LOCK = threading.Lock()
STOP = gpu.STOP
DISPATCH_FLOOR, ABORT_FLOOR = 32_000_000_000, 31_000_000_000
SAFE = re.compile("[a-zA-Z0-9_-]+")
BENCH_PY = str(Path.home() / "vtc-envs/fourier-llava/env/bin/python")


def read(path):
    return json.loads(Path(path).read_text())


def log(root, event, **fields):
    with LOG_LOCK:
        gpu.note(root, event, **fields)


def initial(root):
    config = read(root / "provenance/initial.json")
    assert socket.gethostname() == "gpu41" and Path.home().name == "zengzx" and os.getuid() == Path.home().stat().st_uid
    assert EXP.is_relative_to(Path.home() / "VTC-Research-lt-e002")
    assert root == Path(config["run"]) and root.name == config["run_id"] and root != Path(config["parent"])
    assert root == Path.home() / "vtc-runs/lightweight-training/E002-model-guided-routing" / config["run_id"]
    assert digest(EXP/"PLAN.md") == config["plan_sha256"]
    assert config["cards"] == list(range(8)) and config["hardware"] == "gpu41"
    assert (root/"acceptance/parent.json").is_file()
    return config


def check_app(card, uid, pids):
    incumbent = gpu.parent(card, uid)
    if len(pids) != 1 or not incumbent:
        return None
    pid = pids[0]
    p = gpu.process(pid)
    if not p or not gpu.is_child(pid, card, incumbent[0]) or p[2] in ("T", "Z"):
        return None
    if p[0][:4] != [BENCH_PY, "-B", "-u", gpu.MEASURE] or p[0][5:7] != ["profile", "1"]:
        return None
    try:
        env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return None
    if f"CUDA_VISIBLE_DEVICES={uid}".encode() not in env:
        return None
    return dict(uuid=uid, pid=pid, started=p[3], controller=incumbent[0], controller_start=incumbent[1],
                account=Path.home().name, arm=p[0][4])


def hold(card, uid):
    rows = gpu.query("-i", uid, "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits")
    app = check_app(card, uid, [int(p) for u, p, _ in rows if u == uid])
    if app and len(rows) == 1 and int(rows[0][-1]) >= 12_000:
        return dict(app, mib=int(rows[0][-1]))
    return None


def audit(root, cards, tag, wait=120):
    until, verified = time.monotonic() + wait, {}
    while True:
        state = gpu.snapshot()
        for card in sorted(cards):
            uid, _, pids = state[card]
            if (app := hold(card, uid)) and pids == [app["pid"]]:
                verified[str(card)] = app
            else:
                verified.pop(str(card), None)
        if len(verified) == len(cards) or time.monotonic() >= until:
            break
        time.sleep(1)
    report = dict(time=now(), tag=tag, requested=sorted(cards), cards=verified,
                  complete=len(verified) == len(cards), free_bytes=shutil.disk_usage(root).free)
    write_json(root / "logs" / f"holds-{tag}.json", report)
    log(root, "verified-holds", **{k: v for k, v in report.items() if k != "time"})
    if not report["complete"]:
        raise RuntimeError(f"hold could not be independently verified: {tag}")
    return report


def snapshot(root, tag):
    assert SAFE.fullmatch(tag)
    folder = root / "provenance" / tag
    folder.mkdir(parents=True, exist_ok=False)
    paths = sorted(p for pattern in ("*.md", "*.json", "*.sh", "e002/*.py", "tests/*.py")
                   for p in EXP.glob(pattern) if p.is_file())
    listing = {p.relative_to(EXP).as_posix(): digest(p) for p in paths}
    with tarfile.open(folder / "source.tar.gz", "w:gz") as archive:
        for p in paths:
            archive.add(p, arcname=p.relative_to(EXP).as_posix())
    git = lambda *cmd: subprocess.check_output(["git", "-C", EXP, *cmd])
    (folder / "git.diff").write_bytes(git("diff", "HEAD"))
    (folder / "git.status").write_bytes(git("status", "--short", "--branch"))
    write_json(folder/"source.json", dict(utc=now(), head=git("rev-parse", "HEAD").decode().strip(),
                                        files=listing, tar_sha256=digest(folder/"source.tar.gz")))
    return digest(folder / "source.json")


def guard(root, jobs):
    config = initial(root)
    stage = jobs["stage"]
    assert SAFE.fullmatch(stage) and jobs["run"] == str(root)
    assert jobs["cards"] and len(jobs["cards"]) == len(set(jobs["cards"])) and set(jobs["cards"]) <= set(config["cards"])
    assert jobs["jobs"] and len({j["name"] for j in jobs["jobs"]}) == len(jobs["jobs"])
    manifest = root/"provenance"/stage/"source.json"
    assert digest(manifest) == jobs["source_hash"]
    for name, h in read(manifest)["files"].items():
        if name.startswith("e002/") and digest(EXP/name) != h:
            raise ValueError(f"{name} changed since snapshot")
    for job in jobs["jobs"]:
        folder = Path(job["run"])
        assert SAFE.fullmatch(job["name"]) and folder.resolve() == folder == root/"work"/stage/job["name"]
        assert folder.is_dir() and folder.is_relative_to(root) and not folder.is_relative_to(Path(config["parent"]))
        assert all(p.resolve().is_relative_to(folder) for p in folder.rglob("*"))
        assert digest(folder/"pairs.json") == job["pairs_sha256"] and job["cmd"][0].startswith("e002.inc_")
        assert str(folder/"pairs.json") == job["cmd"][job["cmd"].index("--pairs") + 1]
        src = Path(job["cmd"][job["cmd"].index("--source") + 1])
        assert src.resolve() == src and (src == Path(config["parent"]) or src.is_relative_to(root))
        assert digest(src/"data/MANIFEST.sha256") == job["data_sha256"]
    return jobs


def prepare(root, stage, entries, cards=tuple(range(8))):
    """entries: (label, module, source, pair_ids, n_shards, extra_args)."""
    assert SAFE.fullmatch(stage)
    jobs = []
    checked = initial(root)
    for label, module, src, ids, parts, args in entries:
        assert SAFE.fullmatch(label) and len(set(ids)) == len(ids) and 0 < parts <= len(ids)
        assert re.fullmatch(r"e002\.inc_[a-z_0-9]+", module)
        src = Path(src).resolve(strict=True)
        for i in range(parts):
            name = f"{label}-{i:02d}"
            target = root/"work"/stage/name
            assert target.resolve() == target and target.is_relative_to(root)
            target.mkdir(parents=True, exist_ok=False)
            pairfile = target/"pairs.json"
            write_json(pairfile, list(ids[i::parts]))
            jobs.append(dict(name=name, run=str(target), cmd=[module, "--source", str(src), "--pairs", str(pairfile), *args],
                             pairs_sha256=digest(pairfile), data_sha256=digest(src/"data/MANIFEST.sha256"), n=len(ids[i::parts])))
    out = dict(stage=stage, run=str(root), created=now(), cards=list(cards), source_hash=snapshot(root, stage),
               plan=checked["plan_sha256"], jobs=jobs)
    guard(root, out)
    write_json(root/"config"/(stage+".queue.json"), out)
    return out


def permitted():
    pause = os.environ.get("E002_PAUSE")
    return (time.time() < DEADLINE - 480 and not STOP.is_set()
            and not (pause and Path(pause).exists()))


def execute(root, stage, lease, job):
    folder = Path(job["run"])
    tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = folder/"logs"
    dest.mkdir(exist_ok=True)
    logfile = dest/(tag+".log")
    assert folder.resolve() == root/"work"/stage/job["name"]
    uid, free, current = gpu.snapshot()[lease.card]
    if uid != lease.uid or free < 20_500 or current or not permitted() or shutil.disk_usage(root).free < DISPATCH_FLOOR:
        raise RuntimeError("live preflight failed")
    argv = ["bash", "-c", 'source "$1/env.sh"; shift; exec "$E002_PY" -B -u -m "$@"', "inc", str(EXP), *job["cmd"]]
    env = dict(os.environ, E002_RUN=str(folder), CUDA_VISIBLE_DEVICES=lease.uid, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    begin = time.time()
    log(root, "start", stage=stage, card=lease.card, uuid=lease.uid, name=job["name"], attempt=tag)
    peak, reason, seen, samples = 0, None, False, 0
    with logfile.open("x") as f:
        child = subprocess.Popen(argv, cwd=EXP, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while child.poll() is None:
                if time.time() >= DEADLINE - 250 or STOP.is_set() or shutil.disk_usage(root).free < ABORT_FLOOR:
                    reason = "stop requested or resource limit"
                    STOP.set()
                    break
                try:
                    sample = gpu.query("-i", uid, "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits")
                    samples += 1
                    if any(u != uid or int(pid) != child.pid for u, pid, mb in sample):
                        reason = "unexpected concurrent process"
                        break
                    for u, pid, mb in sample:
                        seen = True
                        peak = max(peak, int(mb))
                except (subprocess.SubprocessError, ValueError, OSError) as exc:
                    log(root, "sample-error", card=lease.card, reason=str(exc))
                try:
                    child.wait(timeout=1.8)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
            code = child.wait()
            result = dict(start=begin, end=time.time(), stage=stage, name=job["name"], argv=argv,
                          log=str(logfile), code=code, reason=reason, attempt=tag, gpu=lease.card,
                          uuid=lease.uid, peak_mib=peak, samples=samples, pid=child.pid, seen=seen,
                          passed=code == 0 and reason is None and seen and peak >= 10_000)
            write_json(dest/(tag+".json"), result)
            write_json(dest/"latest.json", result)
            log(root, "end", card=lease.card, stage=stage, name=job["name"], passed=result["passed"], code=code)
    return result["passed"]


def dispatch(root, spec, terminal=None):
    stage = spec["stage"]
    files = {x["name"]: Path(x["run"])/"logs/latest.json" for x in spec["jobs"]}
    pending = collections.deque(j for j in spec["jobs"] if not files[j["name"]].exists() or not read(files[j["name"]])["passed"])
    used, active, errors = set(), {}, []
    gate = threading.Lock()
    # Drain in-flight work on first worker failure. A second handover to
    # the same faulty code on the just-restored card is rarely useful.
    drain = threading.Event()
    first = time.time()
    log(root, "wave", stage=stage, jobs=len(pending), cards=spec["cards"], free_bytes=shutil.disk_usage(root).free)

    def worker(lease, job):
        try:
            while True:
                if drain.is_set() or not permitted():
                    return
                if not execute(root, stage, lease, job):
                    drain.set()
                    return
                with gate:
                    if drain.is_set() or not pending or not permitted() or shutil.disk_usage(root).free < DISPATCH_FLOOR:
                        return
                    job = pending.popleft()
        finally:
            if terminal is not None:
                with gate:
                    terminal.collect(lease)
            else:
                inc_hold_recover.release(lease)
                audit(root, [lease.card], f"{stage}-{lease.card}-{time.time_ns()}", 100)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(spec["cards"])) as pool:
        while pending or active:
            for card, future in list(active.items()):
                if future.done():
                    active.pop(card)
                    if exc := future.exception():
                        errors.append(str(exc))
                        STOP.set()
            if drain.is_set() or not permitted() or shutil.disk_usage(root).free < DISPATCH_FLOOR:
                break
            if pending:
                for card, (uid, free, pids) in gpu.snapshot().items():
                    if card not in spec["cards"] or card in active or not pending or drain.is_set() or not permitted():
                        continue
                    app = check_app(card, uid, pids)
                    if not app or not hold(card, uid) or gpu.process(app["controller"])[2] == "T":
                        continue
                    with gate:
                        if not pending:
                            break
                        job = pending.popleft()
                    try:
                        lease = gpu.HeldGPU(root, card, (uid, free, pids))
                    except BlockingIOError as error:
                        with gate:
                            pending.appendleft(job)
                        log(root, "deferred", card=card, reason=str(error))
                        continue
                    used.add(card)
                    try:
                        active[card] = pool.submit(worker, lease, job)
                    except BaseException:
                        inc_hold_recover.release(lease)
                        raise
            if pending or active:
                STOP.wait(1)
    for future in active.values():
        if exc := future.exception():
            errors.append(str(exc))
    missing = [name for name, path in files.items() if not path.exists() or not read(path)["passed"]]
    if terminal is not None:
        if not errors and not missing:
            terminal.release()
        else:
            terminal.restore_if_pending()
    if used and (terminal is None or not terminal.committed):
        audit(root, used, f"{stage}-final-{time.time_ns()}")
    log(root, "wave-end", stage=stage, seconds=time.time()-first, missing=missing, errors=errors)
    if errors or missing or list((root/"logs").glob("gpu-*-restore.json")):
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage")
    p.add_argument("--release-on-success",action="store_true",
                   help="Only upon explicit authorization, retire all eight holds after the final O6 wave")
    args = p.parse_args()
    root = run_dir()
    config = initial(root)
    assert SAFE.fullmatch(args.stage)
    for s in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM):
        signal.signal(s, lambda *_: STOP.set())
    with (root/"logs/inc.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "verify":
            audit(root, config["cards"], "all-" + str(time.time_ns()), 30)
        elif args.stage == "verify-release":
            from .inc_final_gpu import verify
            print(json.dumps(verify(root),sort_keys=True))
        else:
            spec = guard(root, read(root/"config"/(args.stage+".queue.json")))
            assert spec["stage"] == args.stage
            if args.release_on_success:
                from .inc_final_gpu import FinalGroup
                with FinalGroup(root,spec) as terminal:
                    dispatch(root,spec,terminal)
            else:
                dispatch(root, spec)


if __name__ == "__main__":
    main()
