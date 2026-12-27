"""T4b/c. Paired RGB-to-host execution with exact online decisions and independent arms."""
import argparse
from collections import defaultdict
import json
import time
import torch
from common import OUT,save,expired
from contrast.runtime import Paths,plans,name
from contrast.score import P
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read
from timing import observe,stat
from accelerated.static import Runtime
from accelerated.audit import models,layouts,sources,metadata


PROBE=["7B.392.b16","7B.392.b16+7B.392.b23/band","7B.392.b16+7B.392.b23/always",
       "3B.672.b23","7B.392.b20+3B.672.b23/band"]


GRAPH_KEYS=set(PROBE[1:]+["7B.392.b18"])


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter_ns()


def timed(fn):
    torch.cuda.reset_peak_memory_stats()
    t=stamp()
    value=fn()
    end=stamp()
    report=dict(seconds=(end-t)*1e-9,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20,allocated_mib=torch.cuda.memory_allocated()/2**20)
    return value,report


def describe(events):
    return dict(**stat([r["ms"] for r in events]),second=sum(r["called"] for r in events),
                peak_mib=max(r["peak_mib"] for r in events),reserved_mib=max(r["reserved_mib"] for r in events),
                err=max(r["error"] for r in events))


def run(p,e,fast,idx,root,order,slots,probe,out):
    cfg=read(root,p+".json")
    r,prep=timed(lambda:Paths(e,p,idx,cfg))
    seed=load_rgb(groups(p)[3][0])
    eager=Runtime(fast,r.banks,r.norm,r.cut)
    replay=Runtime(fast,r.banks,r.norm,r.cut)
    graph_slots=slots if probe else [s for s in slots if name(s) in GRAPH_KEYS]
    _,build=timed(lambda:replay.capture(graph_slots,seed))
    impl=dict(m05=r,cached=eager,graph=replay)
    setup=dict(paths=prep,capture=build,steps=replay.build,banks=metadata(r),norm=r.norm,cut=r.cut)
    rows=r.rows[:10] if probe else r.rows
    images=[load_rgb(row) for row in rows]
    save(p+".json",dict(setup=setup,ids=[q["id"] for q in rows]))
    seen={}
    schedule=[(a,k) for a in slots for k in order if k!="graph" or a in graph_slots]
    for phase in ("warm","forward","reverse"):
        ix=list(range(len(rows)))
        if phase=="reverse":
            ix.reverse()
            schedule=schedule[::-1]
        elif phase=="warm":
            ix=ix[:10]
        for slot,mode in schedule:
            expired()
            key=name(slot)
            method=impl[mode].run
            torch.cuda.reset_peak_memory_stats()
            for j in ix:
                row=rows[j]
                im=images[j]
                begin=stamp()
                z,call=method(im,slot)
                elapsed=(stamp()-begin)*1e-6
                error=r.verify(row,slot,z,call)
                assert seen.setdefault((key,row["id"]),(z,call))==(z,call)
                item=dict(id=row["id"],product=p,mode=mode,arm=key,phase=phase,called=call,score=z,
                          alert=bool(z>r.cut[key]),ms=elapsed,error=error,
                          peak_mib=torch.cuda.max_memory_allocated()/2**20,
                          reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                print(json.dumps(item,allow_nan=False),file=out)
            out.flush()
        print(p,phase,len(ix),len(schedule),flush=True)


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--probe",action="store_true")
    ap.add_argument("--products",nargs="+",choices=P)
    ap.add_argument("--methods",nargs="+",choices=("m05","cached","graph"),default=["m05","cached","graph"])
    a=ap.parse_args()
    root,ctrl,*prior=parents()
    idx=sources(root)
    slots=[s for s in plans() if not a.probe or name(s) in PROBE]
    order=a.methods
    assert len(order)==len(set(order)) and order[0]=="m05"
    products=[P[0]] if a.probe else a.products
    assert len(products)==len(set(products))
    save("protocol.json",dict(root=root,ctrl=ctrl,methods=order,products=products,probe=a.probe,slots=slots,
                              batch=1,warm=10,graph_keys=[name(s) for s in slots if a.probe or name(s) in GRAPH_KEYS],scope="PIL RGB in memory to a synchronized host float",
                              offline="both standalone towers, normalized packed banks, fixed layout, graph recording"))
    with observe(),(OUT/"latency.jsonl").open("x") as out:
        e,loadtime=timed(lambda:models(ctrl))
        fast,static=timed(lambda:layouts(e))
        for p in products:
            run(p,e,fast,idx,root,order,slots,a.probe,out)
    data=defaultdict(list)
    for line in (OUT/"latency.jsonl").read_text().splitlines():
        row=json.loads(line)
        data[row["mode"],row["arm"],row["phase"]=="warm"].append(row)
    stats=[]
    for (mode,arm,warm),records in data.items():
        entry=dict(mode=mode,arm=arm,warm=warm,**describe(records))
        stats.append(entry)
        if not warm:
            print(mode,arm,round(entry["mean_ms"],3),round(entry["p95_ms"],3))
    save("summary.json",dict(products=products,probe=a.probe,load=loadtime,static=static,stats=stats))


if __name__=="__main__":
    main()
