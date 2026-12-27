"""Separate CPU certification of the E006 normal leave-one-out statistics."""
import concurrent.futures as cf
import os
import sys
import time
import subprocess as sp
from control import E,R,ROOT,now,sha,put,cmd,get,append,disks,digest,lock
from launch import TASKS, FROZEN, TOOLPY


def calculate(job):
    index,name = job
    start=time.monotonic()
    base=32+4*(index%6)+(64 if index%12>=6 else 0)
    os.sched_setaffinity(0,range(base,base+4))
    import torch
    torch.set_num_threads(4)
    from support import normal_maps
    info=normal_maps(name)
    return dict(**info,utc=now(),seconds=time.monotonic()-start,cores=list(os.sched_getaffinity(0)))


def run(parent):
    f=get(FROZEN/(parent+".json"))
    new=cmd(TOOLPY,"-B",str(ROOT/"tools/register_run.py"),"--new-id","--host","gpu41")
    folder=TASKS/new
    folder.mkdir()
    print("CPU",new,now(),flush=True)
    files={x:sha(E/x) for x in ("support.py","runio.py","certify.py","env.sh","control.py","launch.py")}
    cfg=dict(name="R00cpu",parent=f["run_id"],run_id=new,command=sys.argv,
             environment=f["environment"],sources=files,hash=f["samples"],threads=4,workers=12,
             utc=now(),before=disks(25_500_000_000,enforce=True))
    put(folder/"frozen.json",cfg,new=True)
    with (folder/"sources.tar.gz").open('xb') as out:
        sp.run(["tar","czf","-",*sorted(files)],stdout=out,check=True)
    from runio import rows,grouped
    names=sorted(grouped(rows(["support"])))
    assert len(names)==27
    started=time.monotonic()
    pending=set(names);futures=set();completed={}
    import multiprocessing as mp
    with cf.ProcessPoolExecutor(max_workers=12,mp_context=mp.get_context("spawn")) as pool:
        while pending or futures:
            for name in sorted(pending):
                if (R/"bank"/name/"verified.json").is_file():
                    future=pool.submit(calculate,(names.index(name),name))
                    futures.add(future)
                    pending.remove(name)
            for job in list(futures):
                if job.done():
                    value=job.result()
                    append(folder/"results.jsonl",value)
                    completed[value["product"]]=value["sha256"]
                    futures.remove(job)
                    print(now(),value["product"],len(completed),round(value["seconds"],1),flush=True)
            if pending and get(TASKS/f["run_id"]/"state.json")["status"] not in ("running","needs-review"):
                raise RuntimeError("missing upstream products "+repr(pending))
            time.sleep(.5)
    assert sorted(completed)==names
    state=dict(run_id=new,utc=now(),sha=sha(folder/"results.jsonl"),products=completed,
               seconds=time.monotonic()-started,after=disks(),config_hash=digest(cfg))
    put(folder/"review.json",state,new=True)
    put(R/"bank/certified.json",state,new=True)
    print("certified",len(completed),sha(R/"bank/certified.json"),flush=True)


if __name__=="__main__":
    with lock("normal-maps"):
        run(sys.argv[1])
