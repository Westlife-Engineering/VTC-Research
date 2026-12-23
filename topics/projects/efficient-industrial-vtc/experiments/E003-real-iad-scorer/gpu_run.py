"""Run one S0 stage under the E001 GPU lease, logging private evidence on gpu41."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pynvml as nv

from ivt.job import allocation, new_id
from ivt.spec import E1, ROOT, RUNS, digest, put, sha

HERE = Path(__file__).resolve().parent
HOME = Path(os.environ["S0_RUNS"]).resolve()


def snapshot(path):
    files = {}
    for directory in (HERE,E1):
        for src in sorted(directory.rglob("*")):
            if (not src.is_file() or "results" in src.parts
                    or src.suffix not in (".py",".cpp",".sh") and src.name!="PLAN.md"):
                continue
            dest = path/"code"/src.relative_to(ROOT)
            dest.parent.mkdir(exist_ok=True,parents=True)
            shutil.copyfile(src,dest)
            files[str(src.relative_to(ROOT))] = sha(dest)
    diff = subprocess.check_output(["git","diff","--binary","HEAD","--",str(HERE),str(E1)],cwd=ROOT)
    (path/"tracked.diff").write_bytes(diff)
    (path/"pip.freeze").write_bytes(subprocess.check_output([sys.executable,"-m","pip","freeze"]))
    files["pip.freeze"] = sha(path/"pip.freeze")
    files["assets.json"] = sha(RUNS/"provenance"/"assets.json")
    put(path/"snapshot.json",files)
    return digest(files)


def launch(index,stage,args):
    assert __debug__ and shutil.disk_usage(HOME).free>48<<30
    uid = allocation(index)
    ident = new_id()
    out = HOME/"jobs"/ident
    out.mkdir()
    cpu = f"{16*index}-{16*index+7}"
    module = {"supply": "supply", "validation": "valgate", "adaptive": "adaptive",
              "seedcheck": "seedcheck", "train_replay": "train_replay"}.get(stage, "s0."+stage)
    cmd = ["taskset","-c",cpu,sys.executable,"-B","-u","-m",module,*args]
    if stage == "train_replay":
        cmd.append(ident)
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=uid,IVT_GPU=uid)
    head = subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip()
    source = snapshot(out)
    assert allocation(index)==uid
    request = dict(run_id=ident,cwd=str(HERE),cmd=cmd,git=head,source=source,
                   device=uid,index=index,stage=stage,start=time.time(),
                   disk_free=shutil.disk_usage(HOME).free)
    put(out/"request.json",request)
    print("START",ident,index,cmd,flush=True)
    h = nv.nvmlDeviceGetHandleByUUID(uid)
    conflict = False
    peak_bytes = peak_temp = 0
    with (out/"output.log").open("x") as log, (out/"monitor.csv").open("x") as monitor:
        print("unix,temp,sm,bytes,power_mw,reasons,other",file=monitor)
        with subprocess.Popen(cmd,cwd=HERE,env=env,stdout=log,stderr=subprocess.STDOUT) as child:
            while child.poll() is None:
                users = {p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(h)}
                users.update(p.pid for p in nv.nvmlDeviceGetGraphicsRunningProcesses(h))
                other = users-{child.pid}
                temp = nv.nvmlDeviceGetTemperature(h,nv.NVML_TEMPERATURE_GPU)
                used = nv.nvmlDeviceGetMemoryInfo(h,nv.nvmlMemory_v2).used
                sm = nv.nvmlDeviceGetClockInfo(h,nv.NVML_CLOCK_SM)
                peak_bytes,peak_temp = max(peak_bytes,used),max(peak_temp,temp)
                print(time.time(),temp,sm,used,nv.nvmlDeviceGetPowerUsage(h),
                      nv.nvmlDeviceGetCurrentClocksThrottleReasons(h),len(other),
                      sep=",",file=monitor,flush=True)
                if other:
                    conflict = True
                    child.terminate()
                    break
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    continue
            rc = child.wait()
    end = time.time()
    files = {p.name:[p.stat().st_size,sha(p)] for p in out.iterdir() if p.is_file()}
    put(out/"exit.json",dict(run_id=ident,rc=rc,conflict=conflict,peak_bytes=peak_bytes,
        peak_temp=peak_temp,seconds=end-request["start"],end=end,
        disk_free=shutil.disk_usage(HOME).free,files=files))
    print("END",ident,rc,round(end-request["start"],3),flush=True)
    return rc


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("gpu",type=int,choices=range(8))
    p.add_argument("stage",choices=("extract4096","fit4096","supply","validation","adaptive","seedcheck","train_replay"))
    p.add_argument("args",nargs=argparse.REMAINDER)
    a = p.parse_args()
    # Training stays single-GPU. Independent frozen design rows have no shared
    # writers with the training rows and can be extracted on a second idle card.
    design = a.stage=="extract4096" and "--role" in a.args and a.args[a.args.index("--role")+1]=="design"
    lease = "design-extract.lock" if design else "single-gpu.lock"
    if a.stage=="supply":
        lease = "supply-"+str(int(a.args[a.args.index("--left")+1]))+".lock"
    with (RUNS/f"gpu-{a.gpu}.lock").open("a") as lock, (HOME/lease).open("a") as one:
        for handle in (lock,one):
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        sys.exit(launch(a.gpu,a.stage,a.args))
