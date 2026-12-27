"""D92. Read-only NVML observations during non-timing work, no CUDA context."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from control import R,E,get,sha,put
from health import REJECT
from study import check_stop, path_for
from tables import output


def config():
    return dict(name="D92",kind="analysis",program="flag_probe.py",decision="records/D92.md",
                samples=[],parents=["R04","T00c"],pred=[],code=["health.py","tables.py","paired.py",
                "results/timing_rejections/evidence.json"],reserve_bytes=50_000_000,
                outputs=["observations.jsonl","initial.txt","final.txt","summary.json","passive.csv","rejected.csv"])


def snapshot(path):
    path.write_bytes(subprocess.check_output(["nvidia-smi","-q","-d","TEMPERATURE,PERFORMANCE"],timeout=30))


def readings():
    import pynvml as nv
    api=(nv.nvmlDeviceGetCurrentClocksThrottleReasons,nv.nvmlDeviceGetCurrentClocksEventReasons)
    h=[nv.nvmlDeviceGetHandleByIndex(i) for i in range(8)]
    uuids=[str(nv.nvmlDeviceGetUUID(x)) for x in h]
    active=R/"state/active.json"
    w=get(active)
    assert w["status"]=="running" and get(R/"queue"/(w["name"]+".json"))["config"]["stage"]=="inference"
    start=time.monotonic()
    for j in range(600):
        check_stop()
        if not active.exists() or get(active).get("run_id")!=w["run_id"] or get(active).get("status")!="running":
            break
        time.sleep(max(0,start+j*.1-time.monotonic()))
        for i,x in enumerate(h):
            k=(j+i)%2
            sm=nv.nvmlDeviceGetClockInfo(x,nv.NVML_CLOCK_SM)
            a=time.monotonic_ns()
            first=api[k](x)
            second=api[1-k](x)
            end=nv.nvmlDeviceGetClockInfo(x,nv.NVML_CLOCK_SM)
            third=api[k](x)
            b=time.monotonic_ns()
            yield dict(run=w["run_id"],uuid=uuids[i],index=i,seq=j,first_api=k,start=a,end=b,
                       sm=sm,end_sm=end,reasons=first,second=second,third=third,
                       power_mw=nv.nvmlDeviceGetPowerUsage(x),
                       temperature=nv.nvmlDeviceGetTemperature(x,nv.NVML_TEMPERATURE_GPU))


def row(name,x):
    assert len({r["index"] for r in x})==1 and [r["seq"] for r in x]==list(range(len(x)))
    y=[r for r in x if r["reasons"]&REJECT]
    z=[r for r in y if 0<r["seq"]<len(x)-1]
    return dict(name=name,index=x[0]["index"],n=len(x),flags=len(y),
                sw=sum(bool(r["reasons"]&32) for r in x),hw=sum(bool(r["reasons"]&64) for r in x),
                sm_min=min(r["sm"] for r in x),sm_max=max(r["sm"] for r in x),
                flagged_sm_min=min((r["sm"] for r in y),default=None),
                flagged_sm_max=max((r["sm"] for r in y),default=None),
                flagged_temp_min=min((r["temperature"] for r in y),default=None),
                flagged_temp_max=max((r["temperature"] for r in y),default=None),
                interior=len(z),isolated=sum(all(not x[r["seq"]+k]["reasons"]&REJECT for k in (-1,1)) for r in z),
                next_read=sum(bool(r["second"]&REJECT) for r in y) if "second" in x[0] else None,
                third_read=sum(bool(r["third"]&REJECT) for r in y) if "third" in x[0] else None)


def main(path):
    import pynvml as nv
    assert get(path)["config"]==config() and os.environ["CUDA_VISIBLE_DEVICES"]==""
    out=path.parent/"out"
    out.mkdir()
    nv.nvmlInit()
    try:
        snapshot(out/"initial.txt")
        data=list(readings())
        snapshot(out/"final.txt")
    finally:
        nv.nvmlShutdown()
    assert len(data)>=800 and len(data)%8==0
    with (out/"observations.jsonl").open("w") as f:
        for r in data:
            print(json.dumps(r),file=f)
    current=[row(data[0]["run"],data[i::8]) for i in range(8)]
    old=[]
    ev=get(E/"results/timing_rejections/evidence.json")
    for tag,a in ev["attempts"].items():
        name="attempt-001/shard-00/health.jsonl"
        p=R/"runs"/a["run_id"]/name
        assert sha(p)==a["hashes"][name]
        old.append(row(tag,[json.loads(t) for t in p.read_text().splitlines()]))
    assert len(old)==16 and sum(r["n"] for r in old)==9314
    output(out,"rejected",old)
    output(out,"passive",current)
    put(out/"summary.json",dict(run=data[0]["run"],samples=len(data),wrapper=sha(Path(nv.__file__)),
        counts={k:dict(Counter(r[k]&REJECT for r in data)) for k in ("reasons","second","third")}),new=True)
    print(len(data),sum(r["flags"] for r in current),flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
