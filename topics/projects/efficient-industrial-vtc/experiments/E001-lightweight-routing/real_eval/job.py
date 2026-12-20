"""Single-card Real-IAD execution. Keep sealed records away from the earlier MMAD ledger."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import pynvml as nv

from ivt.job import allocation,new_id
from ivt.spec import E1,ROOT,RUNS,command,digest,put,sha

EXPERIMENTS = (E1,E1.parent/"E002-defect-context",E1.parent/"E003-real-iad-scorer")


def snapshot(job):
    manifest = {}
    for directory in EXPERIMENTS:
        for src in sorted(directory.rglob("*")):
            if (not src.is_file() or "results" in src.parts
                    or src.suffix not in (".py",".cpp",".sh") and src.name!="PLAN.md"):
                continue
            rel = str(src.relative_to(ROOT))
            target = job/"source"/rel
            target.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(src,target)
            manifest[rel] = sha(target)
    (job/"tracked.diff").write_bytes(subprocess.check_output(
        ["git","diff","--binary","HEAD","--",str(E1.parent)],cwd=ROOT))
    for name in ("pip.freeze","s2prune.diff","assets.json"):
        manifest[name] = sha(RUNS/"provenance"/name)
    put(job/"snapshot.json",manifest)
    return digest(manifest)


def members(h):
    return ({p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(h)}
            | {p.pid for p in nv.nvmlDeviceGetGraphicsRunningProcesses(h)})


def wait_idle(index):
    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(index)
    for _ in range(15):
        if members(h) or nv.nvmlDeviceGetUtilizationRates(h).gpu<=5:
            break
        time.sleep(.25)
    return allocation(index)


def launch(index,experiment,tag,module,args):
    assert __debug__ and shutil.disk_usage(RUNS).free>64<<30
    assert re.fullmatch(r"[a-zA-Z0-9_-]+",tag)
    assert module.startswith(("real_eval.","realbank.","diagnostics."))
    uid = wait_idle(index)
    run = new_id()
    folder = RUNS/experiment/"real-jobs"/run
    dst = folder/"output"
    dst.mkdir(parents=True)
    source = snapshot(folder)
    cmd = ["taskset","-c",f"{index*16}-{index*16+7}",sys.executable,
           "-B","-u","-m",module,*args]
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=uid,IVT_GPU=uid,REAL_OUTPUT=str(dst))
    req = dict(run_id=run,experiment=experiment,tag=tag,index=index,device=uid,module=module,
               git=command("git","rev-parse","HEAD"),source=source,cwd=str(E1),cmd=cmd,
               start=time.time(),disk_free=shutil.disk_usage(RUNS).free)
    put(folder/"request.json",req)
    assert wait_idle(index)==uid
    print("START",run,tag,index,cmd,flush=True)
    h = nv.nvmlDeviceGetHandleByUUID(uid)
    conflict = False
    peak = temperature = 0
    with (folder/"monitor.csv").open("x") as stats,(folder/"output.log").open("x") as log:
        print("unix,temp,sm,bytes,power_mw,reasons,other",file=stats)
        with subprocess.Popen(cmd,env=env,cwd=E1,stdout=log,stderr=subprocess.STDOUT) as task:
            while task.poll() is None:
                other = members(h)-{task.pid}
                temp = nv.nvmlDeviceGetTemperature(h,nv.NVML_TEMPERATURE_GPU)
                used = nv.nvmlDeviceGetMemoryInfo(h,nv.nvmlMemory_v2).used
                sm = nv.nvmlDeviceGetClockInfo(h,nv.NVML_CLOCK_SM)
                peak,temperature = max(peak,used),max(temperature,temp)
                print(time.time(),temp,sm,used,nv.nvmlDeviceGetPowerUsage(h),
                      nv.nvmlDeviceGetCurrentClocksThrottleReasons(h),len(other),
                      sep=",",file=stats,flush=True)
                if other:
                    conflict = True
                    task.terminate()
                    break
                try:
                    task.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    continue
            rc = task.wait()
    end = time.time()
    files = {str(p.relative_to(folder)):[p.stat().st_size,sha(p)] for p in folder.rglob("*")
             if p.is_file() and "source" not in p.relative_to(folder).parts}
    put(folder/"exit.json",dict(run_id=run,rc=rc,conflict=conflict,peak=peak,
            temperature=temperature,seconds=end-req["start"],end=end,
            disk_free=shutil.disk_usage(RUNS).free,files=files))
    print("END",run,tag,rc,round(end-req["start"],2),flush=True)
    return rc


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("gpu",type=int,choices=range(7))
    p.add_argument("experiment",choices=("E001","E002"))
    p.add_argument("tag")
    p.add_argument("module")
    p.add_argument("args",nargs=argparse.REMAINDER)
    a = p.parse_args()
    with (RUNS/f"gpu-{a.gpu}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.exit(launch(a.gpu,a.experiment,a.tag,a.module,a.args))
