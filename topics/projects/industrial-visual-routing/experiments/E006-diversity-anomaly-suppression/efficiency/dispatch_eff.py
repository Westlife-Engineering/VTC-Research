"""Local foreground dispatcher. Never signals anyone except the verified hold via hold.sh."""
from datetime import datetime, timezone
import argparse
import fcntl
import math
import shutil
from time import sleep, monotonic
import traceback

import pynvml as nv
from common_eff import *
from matrix import (CARDS, CORES, BUDGET, HOLD, EXCLUDE, WAVES, SEGMENTS, FIXED, attempts, job, grid)
from lock_eff import check, protocol
from review import acceptance, review, verified, decisions


def now():
    return datetime.now(timezone.utc).isoformat()


def process_ids(h):
    rows = nv.nvmlDeviceGetComputeRunningProcesses(h)
    try:
        rows += nv.nvmlDeviceGetGraphicsRunningProcesses(h)
    except nv.NVMLError_NotSupported:
        pass
    return sorted({int(p.pid) for p in rows})


def snapshot(index):
    assert index in CARDS
    h = nv.nvmlDeviceGetHandleByIndex(index)
    return dict(utc=time(), index=index, uuid=nv.nvmlDeviceGetUUID(h), pids=process_ids(h),
                memory=nv.nvmlDeviceGetMemoryInfo(h).used, temperature=nv.nvmlDeviceGetTemperature(h,nv.NVML_TEMPERATURE_GPU),
                sm=nv.nvmlDeviceGetClockInfo(h,nv.NVML_CLOCK_SM), power_mw=nv.nvmlDeviceGetPowerUsage(h),
                reasons=int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)), load1=os.getloadavg()[0],
                limit_mw=nv.nvmlDeviceGetEnforcedPowerLimit(h), utilization=nv.nvmlDeviceGetUtilizationRates(h).gpu)


def identify(index):
    # Mirror the hold.sh filter, adding uid, exact argument, start and physical GPU identity.
    state = snapshot(index)
    pid, = state["pids"]
    task = Path("/proc")/str(pid)
    assert task.stat().st_uid == os.getuid()
    args = (task/"cmdline").read_bytes().decode().split("\0")
    assert args[0] == str(Path.home()/"vtc-envs/fourier-llava/env/bin/python")
    assert args[1:3] == ["-u",str(HOLD.with_name("hold.py"))] and "--minutes" in args
    env = (task/"environ").read_bytes().split(b"\0")
    assert f"CUDA_VISIBLE_DEVICES={index}".encode() in env
    # hold.sh uses pgrep -f, so also rule out a second matching process for this device.
    pids = command("pgrep","-f",str(HOLD.with_name("hold.py"))).splitlines()
    matching = []
    for p in pids:
        try:
            env = (Path("/proc")/p/"environ").read_bytes().split(b"\0")
        except FileNotFoundError:
            continue
        if f"CUDA_VISIBLE_DEVICES={index}".encode() in env:
            matching.append(int(p))
    assert matching == [pid], matching
    return dict(state=state, owner=os.getuid(), pid=pid, path=args[2],
                minutes=args[args.index("--minutes")+1], start_ticks=(task/"stat").read_text().split()[21])


def handoff(indices, folder):
    assert indices and len(set(indices)) == len(indices) and set(indices) <= set(CARDS)
    assert {int(x) for x in EXCLUDE.read_text().split()} >= set(CARDS)
    proof = {str(i):identify(i) for i in indices}
    args = ["bash",str(HOLD),"stop"," ".join(map(str,indices))]
    put(folder/"handoff.json",dict(utc=now(),checks=proof, command=args, exclude=ref(EXCLUDE),
                                    hold=ref(HOLD), status=command("bash",str(HOLD),"status")))
    print("verified hold", proof, flush=True)
    result = command(*args)
    print(result,flush=True)
    for _ in range(240):
        if all(not snapshot(i)["pids"] and snapshot(i)["memory"] < 512*2**20 for i in indices):
            put(folder/"released.json",dict(utc=now(),result=result,checks=[snapshot(i) for i in indices]))
            return
        sleep(.25)
    raise RuntimeError("hold did not release, no further signals sent")


def resources():
    t = time()
    gpu_h = 0.
    live = []
    for p in attempts(U):
        if (p/"exit.json").exists():
            gpu_h += load(p/"exit.json")["gpu_h"]
        elif (p/"spawn.json").exists():
            meta = load(p/"spawn.json")
            gpu_h += (t-meta["start"])/3600
            live.append(meta["pid"])
    disk = sum(int(command("du","-sb",str(dest)).split()[0]) for dest in (U,F))
    elapsed = (t - datetime.fromisoformat(BUDGET["begin"]).timestamp())/3600
    ratios = [elapsed/BUDGET["wall_hours"], gpu_h/BUDGET["GPU_h"], disk/BUDGET["disk_bytes"]]
    return dict(t=t, elapsed_h=elapsed, gpu_h=gpu_h, disk=disk, live=live,
                disk_remaining=BUDGET["disk_bytes"]-disk, wall_remaining_h=BUDGET["wall_hours"]-elapsed,
                gpu_remaining_h=BUDGET["GPU_h"]-gpu_h, free_disk=shutil.disk_usage(U).free,
                warning=max(ratios) >= .8, hard_limit=max(ratios) >= 1.)


def check_budgets():
    val = resources()
    if val["warning"]:
        print("budget warning",val,flush=True)
    assert not val["hard_limit"] and val["free_disk"] > 2*2**30, val
    return val


def monitor(running):
    for child in running:
        if child["proc"].poll() is None:
            stamp = snapshot(child["index"])
            child["poll"].write(encode(stamp)+b"\n")
            child["poll"].flush()


def spawn(index, stage, lock, spec=None, shards=(0,1), retry_of=None, rounds=None):
    assert index in CARDS and stage in ("smoke","accept","main","segments","flops")
    before = check_budgets()
    devices = {i:snapshot(i)["uuid"] for i in CARDS}
    state = snapshot(index)
    assert not state["pids"] and state["memory"] < 512*2**20, state
    path = U/"attempts"/run_id()
    path.mkdir(parents=True)
    argv = ["taskset","-c",",".join(map(str,CORES[index])),sys.executable,"-B","-u",
            str(F/"worker_eff.py"),str(path)]
    ref_ = ref(U/"accepted.json") if stage in ("main","segments","flops") else None
    if ref_:
        assert load(ref_["path"])["status"] == "accepted"
    dependencies = []
    if stage == "accept":
        dependencies.append(ref(U/"smoke.json"))
    if stage == "flops":
        dependencies.append(ref(U/"matrix.json"))
    req = dict(experiment_id="E006", phase="efficiency", run_id=path.name, parent=U.name, index=index,
               devices=devices, affinity=CORES[index], submitted=time(), stage=stage, budget=before,
               job=spec, shard=shards[0], parts=shards[1], state=state, retry_of=retry_of, rounds=rounds,
               lock=lock, command=argv, dependencies=dependencies, acceptance=ref_)
    signed = put(path/"request.json",req,pretty=True)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=devices[index],JOB_LOCK=signed)
    log = (path/"process.log").open("xb")
    fp = (path/"poll.jsonl").open("xb")
    start = time()
    proc = subprocess.Popen(argv, cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
    log.close()
    meta = dict(start=start,pid=proc.pid,request=signed,affinity=CORES[index],index=index)
    put(path/"spawn.json",meta)
    print("spawn",now(),path.name,stage,spec["name"] if spec else "-",index,proc.pid,flush=True)
    return dict(proc=proc, index=index, poll=fp, path=path, meta=meta, request=req)


def close(child):
    proc, path = child["proc"],child["path"]
    rc = proc.wait()
    stop = time()
    child["poll"].close()
    meta = child["meta"]
    put(path/"exit.json",dict(**meta, exit_code=rc, end=stop, gpu_h=(stop-meta["start"])/3600,
             poll=ref(path/"poll.jsonl"), log=ref(path/"process.log"), state=snapshot(child["index"])),pretty=True)
    print("exit",now(),path.name, rc, round(stop-meta["start"], 2),flush=True)
    if rc:
        print((path/"process.log").read_text(errors="replace")[-2200:],flush=True)
    return rc


def estimate(smoke):
    # One upper-envelope extrapolation from the slowest dry run at each length.
    limits = smoke["max_s"]
    req_s = sum((p["warm"]+100)*2*limits[str(p["fixed"])] for t in grid() for p in t["protocols"])
    other = 550*limits["0"] + 5*sum(limits[str(n)] for n in FIXED[1:]) + 500*limits["0"]*2
    overhead = 12*120
    # Include two additional complete matrices as a deliberately pessimistic reservation.
    gpu = (3*req_s + other + 3*overhead)*1.25/3600
    stat = check_budgets()
    observation = smoke["sources"][0]["raw"]
    disk = int(3*8400*max(32768, 4*observation["bytes"]/smoke["n"]) + 3*2**30)
    return dict(basis="max seconds per length; x1.25, 3 matrices + checks + 120s/worker; >=32KiB per row, 3GiB traces",
        max_s=limits, matrix_gpu_h=req_s/3600, pessimistic_gpu_h=gpu, pessimistic_serial_h=gpu,
        pessimistic_bytes=disk, projected=stat,
        allowed=gpu<min(stat["gpu_remaining_h"],stat["wall_remaining_h"]) and disk<min(stat["disk_remaining"],stat["free_disk"]))


def run_group(tasks, release, lock, stage):
    group = U/"groups"/run_id()
    group.mkdir(parents=True)
    assert not os.environ["CUDA_VISIBLE_DEVICES"]
    assert len(tasks) <= 3 and len({a[0] for a in tasks}) == len(tasks)
    check(lock)
    resources0 = check_budgets()
    available = int(next(l.split()[1] for l in Path("/proc/meminfo").read_text().splitlines() if l.startswith("MemAvailable:")))
    assert available > (48*len(tasks)+10)*1024**2
    assert set(release) <= {v[0] for v in tasks}
    put(group/"start.json",dict(stage=stage,command=[sys.executable,"-B",*sys.argv], release=release,
                   tasks=tasks,lock=lock, resources=resources0, host_avail_kib=available))
    if release:
        handoff(release, group)
    children, completed = [], []
    try:
        for index, opts in tasks:
            children.append(spawn(index,stage,lock,**opts))
        last = monotonic() - 3.
        while children:
            if monotonic() - last >= 3.:
                monitor(children)
                last = monotonic()
            for child in list(children):
                if child["proc"].poll() is None:
                    continue
                children.remove(child)
                rc = close(child)
                completed.append((child["path"], rc))
            if children:
                sleep(.2)
    finally:
        while children:
            monitor(children)
            for child in list(children):
                if child["proc"].poll() is not None:
                    children.remove(child)
                    close(child)
            if children:
                sleep(3)
    put(group/"end.json",dict(utc=now(), resources=resources(), finished=[(p.name,rc) for p,rc in completed]))
    return completed


def final_placement(stage, todo, prior):
    """After two alert rejections on one card, try its idle NUMA-local peer.
    Only the placement changes. Never consult latency or change the retry limit.
    """
    if stage!="main" or not todo:
        return todo
    remap={2:3,3:2}
    def recurrent(index, opts):
        m=opts["spec"]["labels"][1]
        for n in opts["spec"]["lengths"]:
            history=prior[m,stage,n]
            if len(history)==2 and all(r["status"]=="rejected" and "instant" in r["reason"]
                                      and r["card"]==index for r in history):
                return True
        return False
    if not all(recurrent(i, opts) for i,opts in todo):
        return todo
    if any(i not in remap for i,_ in todo):
        return todo
    targets=[(remap[i],opts) for i,opts in todo]
    states=[snapshot(i) for i,_ in targets]
    if any(s["pids"] or s["memory"]>=512*2**20 for s in states):
        return todo
    print("two health rejections on the same device, final same-NUMA reassignment",
          [(opts["spec"]["labels"][1],i) for i,opts in targets],flush=True)
    return targets


def measured(tasks, release, lock, stage):
    assert stage in ("main","segments")
    todo = []
    prior = decisions(stage)
    for index, method in tasks:
        lengths = FIXED if stage=="main" else (0,)
        missing = [n for n in lengths if not prior[method,stage,n] or
                   prior[method,stage,n][-1]["status"]!="accepted"]
        retry = {str(n):prior[method,stage,n][-1]["run"] for n in missing if prior[method,stage,n]}
        left = [n for n in missing if len(prior[method,stage,n]) < 3]
        if left:
            rounds = {str(n):len(prior[method,stage,n])+1 for n in left}
            todo.append((index,dict(spec=job(method,stage,left), retry_of=retry, rounds=rounds)))
    if not todo:
        return
    todo = final_placement(stage, todo, prior)
    results = run_group(todo,release,lock,stage)
    for path, rc in results:
        req = load(path/"request.json")
        if rc:
            verdicts = [dict(run=path.name, parent=req["retry_of"], method=req["job"]["labels"][1],
                       stage=stage,fixed=n,attempt=req["rounds"][str(n)],card=req["index"], status="failed",
                       reason=f"worker exit {rc}",log=ref(path/"process.log")) for n in req["job"]["lengths"]]
        else:
            verdicts = review(path)
        put(path/"health.json",dict(decisions=verdicts,exit=ref(path/"exit.json"),utc=now()),pretty=True)
        print("health",path.name,[(r["fixed"],r["status"],r["reason"]) for r in verdicts],flush=True)
    assert all(rc==0 for _,rc in results), "worker error, inspect before spending a retry"


def sweep(lock, wave=None, release=()):
    # One pair's failure never discards good lengths; fresh children handle only rejected lengths.
    if wave is not None:
        tasks = list(WAVES[wave].items())
        for turn in range(3):
            measured(tasks,release if turn==0 else [],lock,"main")
    else:
        for i,method in enumerate(SEGMENTS):
            for turn in range(3):
                measured([(7,method)],release if i==0 and turn==0 else [],lock,"segments")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("smoke","accept","wave1","wave2","segments","flops","inspect"))
    parser.add_argument("--release",type=int,nargs="+",choices=CARDS,default=[])
    opt = parser.parse_args()
    nv.nvmlInit()
    assert platform.node()=="gpu41" and not os.environ["CUDA_VISIBLE_DEVICES"]
    if opt.stage=="inspect":
        print("resources", resources())
        print("EXCLUDE", EXCLUDE.read_text())
        for i in CARDS:
            print(i,identify(i))
        return
    lock = ref(sorted((U/"locks").glob("*/lock.json"))[-1])
    check(lock)
    stage = opt.stage
    with (U/(stage+".lock")).open("a") as target:
        fcntl.flock(target, fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage in ("smoke","accept"):
            output = U/("smoke.json" if stage=="smoke" else "accepted.json")
            assert not output.exists()
            if stage=="accept":
                assert load(U/"smoke.json")["estimate"]["allowed"]
            tasks = [(2,{})] if stage=="smoke" else [(2,dict(shards=(0,2))),(3,dict(shards=(1,2)))]
            paths = run_group(tasks,opt.release,lock,stage)
            assert all(rc==0 for _,rc in paths)
            record = acceptance([p for p,_ in paths],stage)
            if stage=="smoke":
                record["estimate"] = estimate(record)
                print("estimate",record["estimate"],flush=True)
            receipt(output,dict(**record,lock=lock))
            print(stage,record["status"],record["n"],record["actions"],flush=True)
        elif stage in ("wave1","wave2","segments"):
            assert load(U/"accepted.json")["status"] == "accepted"
            assert load(U/"smoke.json")["estimate"]["allowed"]
            sweep(lock,None if stage=="segments" else int(stage[-1])-1,opt.release)
        else:
            all_decisions = decisions()
            expected = {(t["labels"][1],t["name"].split("-")[0],n) for t in grid() for n in t["lengths"]}
            assert expected == set(all_decisions) and all(x[-1]["status"]=="accepted" or len(x)==3
                                                   for x in all_decisions.values())
            if not (U/"matrix.json").exists():
                receipt(U/"matrix.json",dict(results=[r for values in all_decisions.values() for r in values]))
            assert not (U/"cost.json").exists()
            paths = run_group([(7,{})],opt.release,lock,stage)
            path, rc = paths[0]
            assert rc==0
            _, rec, _, _ = verified(path)
            assert rec["n"] == 500
            receipt(U/"cost.json",dict(run=path.name, raw=rec["raw"],done=ref(path/"done.json")))


if __name__ == "__main__":
    main()
