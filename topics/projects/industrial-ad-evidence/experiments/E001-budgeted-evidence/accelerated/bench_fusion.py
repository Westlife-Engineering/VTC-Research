"""T4f. Single-score and multiple-score host synchronization with one or four PIL workers."""
import argparse
import json
import time
from collections import defaultdict
import torch

from common import OUT,expired,save
from contrast.runtime import Paths
from contrast.score import P
from evidence.verify import groups
from roles.data import load_rgb
from scorecard import parents,read
from accelerated.audit import sources,models,layouts,metadata
from accelerated.bench import stamp,timed,describe
from accelerated.fusion import Online,CROSS,ROUTES,FUSED,LABEL,schedule
from accelerated.static import Runtime
from accelerated.stripes import Stripes


def check_original(p,base,new):
    assert base["ids"]==new["ids"]
    active={}
    for arm,label in LABEL.items():
        if arm==CROSS:
            a,b=ROUTES[arm]
            used=set(base["plans"][a+"+"+b]["actions"])
            z=[(x+y)/2 if i in used else x for i,(x,y) in
               enumerate(zip(base["z"][a],base["z"][b],strict=True))]
        else:
            used=set(new["calls"][label])
            z=new["scores"][label]
        cut=max(z[:16])
        if arm in ROUTES:
            a,b=ROUTES[arm]
            expected={j for j,x in enumerate(base["z"][a]) if abs(x-max(base["z"][a][:16]))<=1}
            assert used==expected
        else:
            assert not used
        for j,ident in enumerate(new["ids"]):
            active[arm,ident]=z[j],j in used,cut
    return active


def run(p,e,fast,idx,root,m06,worker,probe,out):
    cfg=read(root,p+".json")
    oracle=check_original(p,cfg,read(m06,p+".json"))
    r,prep=timed(lambda:Paths(e,p,idx,cfg))
    runner=Online(Runtime(fast,r.banks,r.norm,r.cut),worker)
    rows=r.rows[:10] if probe else r.rows
    images=[load_rgb(row) for row in rows]
    setup=dict(paths=prep,banks=metadata(r),norm=r.norm,cut={a:oracle[a,rows[0]["id"]][2] for a in LABEL})
    save(p+".json",dict(setup=setup,ids=[q["id"] for q in rows]))
    seen={}
    for phase in ("warm","forward","reverse"):
        ix=list(range(len(rows)))
        order=schedule()
        if phase=="reverse":
            ix.reverse()
            order.reverse()
        if phase=="warm":
            ix=ix[:10]
        for arm,mode in order:
            expired()
            torch.cuda.reset_peak_memory_stats()
            for j in ix:
                row=rows[j]
                image=images[j]
                cpu=time.process_time_ns()
                begin=stamp()
                z,extra=runner.run(image,arm,mode)
                elapsed=(stamp()-begin)*1e-6
                cpu_ms=(time.process_time_ns()-cpu)*1e-6
                value,expected,cut=oracle[arm,row["id"]]
                err=abs(z-value)
                called=extra and arm in ROUTES
                assert err<1.e-11 and called==expected and (z>cut)==(value>cut),(arm,err,called,expected)
                assert extra==(called or arm in FUSED)
                assert seen.setdefault((arm,row["id"]),(z,extra))==(z,extra)
                reads=len(FUSED[arm]) if arm in FUSED else 1+int(called)
                obs=dict(id=row["id"],product=p,mode=mode,arm=arm,label=LABEL[arm],phase=phase,called=called,
                         reads=reads,score=z,alert=bool(z>cut),ms=elapsed,cpu_ms=cpu_ms,error=err,
                         peak_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                print(json.dumps(obs,allow_nan=False),file=out)
            out.flush()
        print(p,phase,len(ix),len(order),flush=True)


@torch.inference_mode()
def main():
    from timing import observe
    ap=argparse.ArgumentParser()
    ap.add_argument("--probe",action="store_true")
    ap.add_argument("--products",nargs="+",choices=P)
    a=ap.parse_args()
    root,ctrl,m06,*prior=parents()
    assert read(m06)["source"]==root
    idx=sources(root)
    products=[P[0]] if a.probe else a.products
    assert len(products)==len(set(products))
    save("protocol.json",dict(root=root,ctrl=ctrl,m06=m06,schedule=schedule(),labels=LABEL,products=products,
                              probe=a.probe,batch=1,warm=10,scope="in-memory RGB to synchronized host score",
                              parallel="4 persistent PIL worker threads, single current image, integral box",
                              cpu="process time includes synchronization and host monitor",
                              actions="fixed fusion calls are false; reads counts the actual measured scores"))
    with observe(),(OUT/"latency.jsonl").open("x") as out:
        e,loadtime=timed(lambda:models(ctrl))
        fast,static=timed(lambda:layouts(e))
        seed=load_rgb(groups(products[0])[3][0])
        def start_workers():
            pool=Stripes(4)
            pool(seed,392)
            pool(seed,672)
            return pool
        worker,worker_info=timed(start_workers)
        try:
            for p in products:
                run(p,e,fast,idx,root,m06,worker,a.probe,out)
        finally:
            worker.close()
    data=defaultdict(list)
    for line in (OUT/"latency.jsonl").read_text().splitlines():
        row=json.loads(line)
        data[row["mode"],row["arm"],row["phase"]=="warm"].append(row)
    stats=[]
    for (mode,arm,warm),records in data.items():
        obs=dict(mode=mode,arm=arm,warm=warm,**describe(records))
        stats.append(obs)
        if not warm:
            print(mode,arm,round(obs["mean_ms"],3),round(obs["p95_ms"],3))
    save("summary.json",dict(products=products,probe=a.probe,load=loadtime,static=static,threads=worker_info,stats=stats))


if __name__=="__main__":
    main()
