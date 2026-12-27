"""B1 wall-clock time from decoded in-memory RGB to both host scores. Never use query caches."""
from __future__ import annotations
from contextlib import ExitStack
from pathlib import Path
import os
import gc
import time
import traceback
import torch
from control import put, get, append, sha, digest, now
from runio import Shard,rows,rgb,product
from health import Health,HealthError,verify
import cadence
from timing_abort import fail_on_flag
from frontend import Host
from online import Online
from timing_schedule import sequence


@torch.inference_mode()
def run(ex):
    cfg=ex.cfg
    assert ex.i==0 and ex.n==1 and cfg["max_workers"]==1
    assert cfg["stage"]=="latency" and not any(cfg.get(k) for k in ("cache_run","write_cache","audit"))
    assert cfg["warmup"]==10 and cfg["passes"]==2 and cfg["cache"]=="pinned_host"
    assert cfg["samples"]==["latency_warm",cfg["pool"]]
    idle=cadence.prepare(cfg)
    if cfg["pool"]=="latency_B":
        from confirmation_gate import verified_rows,sequence as plan_order
        test=verified_rows("latency_B",cfg)
    else:
        plan_order=sequence
        test=rows([cfg["pool"]])
    warm=rows(["latency_warm"])
    samples={s["id"]:s for s in warm+test}
    arms=cfg["arms"]
    order=list(plan_order(arms,warm,test,cfg["pool"]))
    plan=[(j,sid,arm) for j,sid,cycle in order for arm in cycle]
    files={name:ex.w/(name+".jsonl") for name in ("warm","timings","health")}
    summary=ex.w/"health.json"; setup=ex.w/"setup.json"
    start=time.monotonic()
    host=Host()
    uid=os.environ["CUDA_VISIBLE_DEVICES"]; pid=os.getpid()
    assert torch.cuda.device_count()==1 and torch.cuda.current_device()==0 and "RTX 3090" in torch.cuda.get_device_name()
    hot=time.monotonic()
    provenance={}
    if "depth_clock.py" in cfg["code"]:
        from depth_clock import DepthOnline as Engine
    elif "packed_clock.py" in cfg["code"]:
        from packed_clock import PackedOnline as Engine
        from packed_window import preflight
        provenance["tower"]=preflight(host)
    elif "mask_clock.py" in cfg["code"]:
        from mask_clock import MaskOnline as Engine
        from mask_reuse import preflight
        provenance["tower"]=preflight(host)
    elif "budget_clock.py" in cfg["code"]:
        from budget_clock import BudgetOnline as Engine
        assert "budget_online" in cfg["extensions"].values()
    else:
        Engine=Online
    online=Engine(arms,[product(s) for s in samples.values()],cfg["k"],cfg.get("extensions",{}))
    preloaded=time.monotonic()
    put(setup,dict(utc=now(),pid=pid,uuid=uid,device=torch.cuda.get_device_name(),model_s=hot-start,
                   bank_s=preloaded-hot,plan=digest(plan),**provenance,resident_bytes=online.resident,
                   execution_payload_bytes=online.execution_payload_bytes,library=online.meta,
                   scopes=dict(initial="decoded RGB",final="host logp(Yes) - logp(No) with CUDA sync",
                               measurement="monotonic_ns",batch=1,decode=0,projection="all",
                               cache="CPU pinned only",profiling=False),cpu=sorted(os.sched_getaffinity(0))),
        new=True)
    readings=[]
    def sample(monitor,counters=False):
        v=monitor.sample(counters)
        append(files["health"],v)
        readings.append(v)
        if cfg.get("health_policy") != "paired-events-v1":
            fail_on_flag(v)
        return v["seq"]
    count=0;run_peak=0
    gc.collect()
    torch.cuda.synchronize()
    try:
        with Health(uid,pid) as monitor:
            sample(monitor,True)
            for j,sid,cycle in order:
                s=samples[sid]
                key=product(s)
                with rgb(s) as image:
                    image.load()
                    assert image.mode=="RGB"
                    for arm in cycle:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        cadence.pause(idle)
                        before=sample(monitor)
                        t0=time.monotonic_ns()
                        response=online.request(host,image,key,arm)
                        torch.cuda.synchronize()
                        t1=time.monotonic_ns()
                        after=sample(monitor)
                        peak=torch.cuda.max_memory_allocated()
                        reserved=torch.cuda.max_memory_reserved()
                        run_peak=max(peak,run_peak)
                        rec=online.describe(response,key,arm)
                        del response
                        line=dict(id=sid,sha256=s["sha256"],role=s["role"],arm=arm,pass_id=j,
                                  request=count,uuid=uid,pid=pid,before=before,after=after,
                                  start_ns=t0,end_ns=t1,ms=(t1-t0)/1_000_000,peak_bytes=peak,
                                  reserved_bytes=reserved,all_products_bytes=online.resident[arm],**rec)
                        append(files["warm" if j<0 else "timings"],line)
                        count+=1
                        if count==1 or count%10==0 or count==len(plan):
                            ex.progress(rows=count,total=len(plan),pass_id=j,id=sid,arm=arm,peak=peak)
            sample(monitor,True)
        ok=verify(readings,uid,pid,expected_requests=len(plan),policy=cfg.get('health_policy'))
        cadence.verify(readings,cfg)
        put(summary,ok,new=True)
    except HealthError as fault:
        put(summary,fault.summary,new=True)
        raise
    ex.finish([*files.values(),summary,setup],arms=arms,images=len(test),rows=count-len(arms)*10,
              warm=len(arms)*10,plan=digest(plan),id_hash=digest([s["id"] for s in test]),
              health=sha(summary),peak_run_bytes=run_peak,peak_scope="last request, full per-request peaks in timings.jsonl")


if __name__=="__main__":
    ex=Shard()
    try:
        run(ex)
    except BaseException as error:
        state=dict(utc=now(),error=repr(error),trace=traceback.format_exc(),
                   oom=isinstance(error,torch.cuda.OutOfMemoryError))
        if torch.cuda.is_initialized():
            state.update(peak_bytes=torch.cuda.max_memory_allocated(),reserved_bytes=torch.cuda.max_memory_reserved())
        put(ex.w/"error.json",state,new=True)
        raise
