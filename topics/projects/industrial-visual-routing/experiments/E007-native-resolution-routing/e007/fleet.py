"""gpu41 E007 dispatch. No CUDA here: the scheduler only starts one worker per free card,
re-queues failed shards up to twice, and records GPU windows for the resource ledger.

    python -m e007.fleet plan  [--size 120] [--max-pixels N] [--stop-after "2026-12-19 12:00:00"]
    python -m e007.fleet run
    python -m e007.fleet status
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess as sp
import time

from .common import DATASETS, EXP, PY, R, code_hashes, git_head, load, log, put

Q = R / "queue"
FLEET = R / "fleet"


def plan(size, max_pixels, stop_after, resize=None):
    from .data import Dataset, install_manifests
    manifests = install_manifests()
    stop = time.mktime(time.strptime(stop_after, "%Y-%m-%d %H:%M:%S")) if stop_after else None
    cfg = dict(max_pixels=max_pixels, resize=list(resize) if resize else None, verify=False,
               budget="round(N/3) visual rows per image", vision_attention="library SDPA (math kernel), untouched",
               cuda_alloc_conf="expandable_segments:True", shard_size=size, stop_after=stop, created=time.time(),
               code=code_hashes(), git=git_head(), manifests=manifests)
    path = R / "config.json"
    if path.exists():
        old = load(path)
        assert old["shard_size"] == size and old["max_pixels"] == max_pixels and old["resize"] == cfg["resize"], \
            "a different plan is already installed; inspect R/config.json"
        cfg = old
    else:
        put(path, cfg, pretty=True)
    for d in ("pending", "active", "done", "failed"):
        (Q / d).mkdir(parents=True, exist_ok=True)
    written = 0
    for ds in DATASETS:
        data = Dataset(ds)
        for cat in data.cats:
            written += write(dict(kind="bank", key=f"0bank--{ds}-{cat}", ds=ds, cat=cat, ids=[], attempt=1))
        groups = {}
        for phase in ("cal", "test"):
            for i, s in enumerate(getattr(data, phase)):
                groups.setdefault((phase, s["category"]), []).append(s["id"])
        index = {}
        for (phase, cat), ids in groups.items():
            for j in range(0, len(ids), size):
                index[cat] = index.get(cat, 0) + 1
                key = f"{phase}--{index[cat]:03d}--{ds}-{cat}"
                written += write(dict(kind="score", key=key, ds=ds, cat=cat, phase=phase, ids=ids[j:j + size], attempt=1))
    log("plan", written, "new shards;", "config", json.dumps({k: v for k, v in cfg.items() if k not in ("code", "manifests")}))
    return written


def write(shard):
    key = shard["key"]
    for d in ("pending", "active", "done", "failed"):
        if any(p.name.startswith(key + ".") for p in (Q / d).glob(key + "*")):
            return 0
    put(Q / "pending" / f"{key}.json", shard)
    return 1


def devices():
    def query(flag):
        raw = sp.check_output(["nvidia-smi", flag, "--format=csv,noheader,nounits"], timeout=10, text=True)
        return [[t.strip() for t in row.split(",")] for row in raw.splitlines() if row.strip()]
    units = {}
    for idx, uid, name, total, used, util in query("--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu"):
        units[int(idx)] = dict(uuid=uid, name=name, total=int(total), used=int(used), util=int(util), pids=[])
    for uid, pid in query("--query-compute-apps=gpu_uuid,pid"):
        for entry in units.values():
            if entry["uuid"] == uid:
                entry["pids"].append(int(pid))
    return units


def is_free(state):
    return not state["pids"] and state["used"] <= 800


def alive(pid):
    """False once the worker has exited. A worker that has exited is collected here, so it does
    not linger as a zombie that would keep the scheduler waiting forever."""
    try:
        return os.waitpid(pid, os.WNOHANG)[0] == 0
    except ChildProcessError:  # launched by an earlier scheduler: no status to collect
        try:
            with open(f"/proc/{pid}/stat") as fp:
                return fp.read().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False


def requeue(limit=2, delay=45):
    """A failed shard returns to the queue until it has failed ``limit`` + 1 times."""
    moved = []
    for p in sorted((Q / "failed").glob("*.json")):
        parts = p.name.split(".")
        attempt = int(parts[-3])
        stamp = int(parts[-2]) / 1e9
        if attempt > limit or time.time() - stamp < delay:
            continue
        shard = load(p)
        if any(q.name.startswith(shard["key"] + ".") for d in ("pending", "active", "done") for q in (Q / d).glob(shard["key"] + "*")):
            continue
        shard["attempt"] = attempt + 1
        shard["retried"] = time.time()
        put(Q / "pending" / f"{shard['key']}.json", shard)
        p.rename(p.with_name(p.name + ".requeued"))
        moved.append(shard["key"])
    return moved


def counts():
    return {d: sorted(p.name for p in (Q / d).glob("*.json")) for d in ("pending", "active", "done", "failed")}


def run():
    assert socket.gethostname().split(".")[0] == "gpu41", "authorized host only"
    FLEET.mkdir(parents=True, exist_ok=True)
    lock = (FLEET / "scheduler.lock").open("a")
    import fcntl
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = load(R / "config.json")
    assert cfg["code"] == code_hashes(), "code changed since the plan; re-plan or restore"
    workers = {}
    if (FLEET / "workers.json").exists():
        workers = {int(g): v for g, v in load(FLEET / "workers.json").items()}
    inventory = {g: d["uuid"] for g, d in devices().items()}
    announce("watch", config={k: v for k, v in cfg.items() if k not in ("code", "manifests")}, inventory=inventory)
    while True:
        state = counts()
        moved = requeue()
        if moved:
            announce("requeue", keys=moved)
        workers = {g: v for g, v in workers.items() if alive(v["pid"])}
        now = time.time()
        work_left = bool(state["pending"]) or bool(state["active"]) or bool(workers)
        if not work_left:
            announce("drained", failed=len(state["failed"]))
            break
        stop = cfg.get("stop_after")
        launching = not (stop and now >= stop)
        if launching and state["pending"]:
            try:
                observed = devices()
            except Exception as exc:
                announce("inventory_unavailable", reason=str(exc))
                observed = {}
            for g, dev in observed.items():
                if g in workers or inventory.get(g) != dev["uuid"] or not is_free(dev):
                    continue
                if not state["pending"]:
                    break
                log_path = R / "logs" / f"worker-gpu{g}-{now:.0f}.log"
                cmd = [str(PY), "-B", "-u", "-m", "e007.worker", "--gpu", str(g), "--uuid", dev["uuid"]]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=dev["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID",
                           PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(EXP), HF_HUB_OFFLINE="1",
                           TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                           OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONNOUSERSITE="1")
                with log_path.open("xb") as fp:
                    proc = sp.Popen(cmd, cwd=EXP, stdout=fp, stderr=sp.STDOUT, env=env, start_new_session=True)
                workers[g] = dict(pid=proc.pid, started=now, log=str(log_path.relative_to(R)))
                announce("launch", gpu=g, pid=proc.pid, log=str(log_path))
        time.sleep(8)



def announce(event, **fields):
    FLEET.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(time=time.time(), event=event, **fields), sort_keys=True)
    with (FLEET / "events.jsonl").open("a") as fp:
        fp.write(line + "\n")
    print(line, flush=True)


def status():
    state = counts()
    pending, active = state["pending"], state["active"]
    total = sum(len(v) for v in state.values())
    print(f"queue: pending {len(pending)}  active {len(active)}  done {len(state['done'])}  failed {len(state['failed'])}  total {total}")
    cfg = load(R / "config.json")
    print("config:", {k: v for k, v in cfg.items() if k not in ("code", "manifests")})
    for p in sorted((R / "workers").glob("gpu*.json")):
        w = load(p)
        if w.get("kind") == "score":
            print(f"  GPU {w['gpu']}: {w['key']} {w['done']}/{w['of']} {w['seconds_per_image']:.2f} s/img  ETA {time.strftime('%H:%M', time.localtime(w['eta']))}")
        else:
            print(f"  GPU {w['gpu']}: {w.get('kind')} {w.get('key', '')}")
    images = sum(w.get("images", 0) for w in workers_exit())
    print("finished images:", images)
    try:
        for idx, d in sorted(devices().items()):
            print(f"  card {idx}: used {d['used']} MiB util {d['util']}% pids {d['pids']}")
    except Exception as exc:
        print("nvidia-smi failed", exc)


def workers_exit():
    return [load(p) for p in sorted((R / "workers").glob("gpu*.exit-*.json"))]


def ledger():
    """GPU hours: every worker window (first CUDA use to exit) plus separately logged jobs."""
    rows = []
    for w in workers_exit():
        rows.append(dict(kind="worker", gpu=w["gpu"], start=w["started"], end=w["ended"],
                         hours=(w["ended"] - w["started"]) / 3600, images=w.get("images"), shards=w.get("shards")))
    for p in sorted((R / "jobs").glob("*.json")):
        j = load(p)
        rows.append(dict(kind=j.get("kind", "job"), gpu=j.get("gpu"), start=j["start"], end=j["end"],
                         hours=(j["end"] - j["start"]) / 3600, images=j.get("images"), name=p.stem))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "status", "ledger", "replan-code"])
    ap.add_argument("--size", type=int, default=120)
    ap.add_argument("--max-pixels", type=int, default=0)
    ap.add_argument("--stop-after", default="")
    ap.add_argument("--resize", default="")
    a = ap.parse_args()
    if a.cmd == "plan":
        plan(a.size, a.max_pixels or None, a.stop_after, [int(v) for v in a.resize.split("x")] if a.resize else None)
    elif a.cmd == "run":
        run()
    elif a.cmd == "replan-code":
        # Only after a deliberate fix in a runtime file and before restarting the scheduler.
        path = R / "config.json"
        cfg = load(path)
        old = cfg["code"]
        cfg["code"] = code_hashes()
        cfg.setdefault("code_history", []).append(dict(time=time.time(), old=old))
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, sort_keys=True, indent=1))
        os.replace(tmp, path)
        announce("replan_code", old=old, new=cfg["code"])
    elif a.cmd == "status":
        status()
    else:
        for row in ledger():
            print(json.dumps(row, sort_keys=True))
        print("GPU hours", round(sum(r["hours"] for r in ledger()), 4))
