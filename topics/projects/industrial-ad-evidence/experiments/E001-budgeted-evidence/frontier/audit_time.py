"""DINO27c. Verify a complete locked timing block, including the fixed controls."""
from collections import defaultdict
import csv
import numpy as np
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl,save
from contrast.score import P
from evidence.verify import mask_pixels
from frontier.live import ADAPTIVE,TILES_ALL,plan,check,references
from mapfusion.area import covered
from mapfusion.audit import paired
from mapfusion.live import oracle
from mapfusion.subpixel import SUB
from scorecard import parents,read,table,metric,dump_metrics
from smalltower.stream import cycle
from smalltower.views import View
from subpatch.check_live import verify,summarize_arm,target
from subpatch.fixed import BUDGET


def fixed_cost(v,i,trial,truth,meta):
    seq=(trial.x,trial.y) if trial.y else (trial.x,)
    total=work=patches=0
    aggregate=[]
    for k,(a,rec) in enumerate(zip(seq,v["obs"],strict=True)):
        fitted=np.array(meta["direct"]["fit"][a.name])
        assert fitted.shape==(16,len(a.taps))
        side=a.side;n=(side//14)**2
        tile=TILES_ALL[side]
        patches+=n
        levels=[]
        for j,t in enumerate(a.taps):
            name=View(side,(t,),a.method).name
            z=truth[name+".raw"]
            assert np.allclose(fitted[:,j],z[:16],atol=2.e-6,rtol=0)
            norm=(rec["raw"][j]-fitted[:,j].mean())/fitted[:,j].std()
            levels.append(norm)
            q,rd=rec["work"][j],rec["rounds"][j]
            if tile:
                assert (q,rd) in ((64,1),(320,2),(320+n,3))
            else:
                assert (q,rd)==(n,1)
            if t==12 and k==len(seq)-1:
                q+=v["extra"]
            total+=8*n*(q+4*tile**2)
            work+=q
        aggregate.append(np.mean(levels))
    assert abs(np.mean(aggregate)-v["score"])<1.e-10
    assert v["cut"]==meta["direct"]["cut"][trial.name]
    return dict(dots=total,patches=patches,full_queries=work)


def audit(run):
    summary=read(run)
    uuid,nobs=exclusive(run)
    family=summary["family"]
    fixed=summary["reference"];source=summary["source"]
    arms=plan(family)
    methods=list(arms)+list(ADAPTIVE)
    assert summary["arms"]==methods and summary["batch"]==1 and not summary["probe"]
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==summary["total"]==len(methods)*1072
    logs=[];items=[];pos=0;setup=[]
    for p in P:
        expired()
        rows,h,g,refs,pre=oracle(read(fixed)["prior"],p)
        truth,adapt=references(source,fixed,p)
        dev=rows[16:]
        meta=read(run,p+".json")
        assert meta["ids"]==[r["id"] for r in dev]
        assert meta["train"]==[r["id"] for r in rows[:16]]
        assert meta["refs"]==[r["id"] for r in refs]
        assert read(source,p+".json")["ids"]==[r["id"] for r in rows+h]
        setup.append(dict(product=p,resident_mib=meta["resident_mib"],**{
            key+"_ms":meta[key]["seconds"]*1000 for key in ("build","build_fixed","fit","fit_fixed")}))
        items+=dev
        seen={}
        data=defaultdict(list)
        for phase,order,indices in cycle(dev,methods,p):
            for k in order:
                for i in indices:
                    v=events[pos];pos+=1
                    assert (v["arm"],v["product"],v["phase"],v["index"],v["id"])==(k,p,phase,i,dev[i]["id"])
                    assert np.isfinite(v["ms"]) and v["ms"]>0 and v["cpu_ms"]>0
                    check(v,k,i+16,truth,adapt,arms)
                    if k in ADAPTIVE:
                        cost=verify(dict(v,arm=k+".alert"),i+16,adapt,pre,{})
                    else:
                        cost=fixed_cost(v,i+16,arms[k],truth,meta)
                    z={q:a for q,a in v.items() if q not in ("ms","cpu_ms","phase","above_mib","peak_mib","reserved_mib")}
                    assert z==seen.setdefault((i,k),z)
                    data[i,k].append(dict(**v,**cost))
        for i,r in enumerate(dev):
            cache={}
            if r["tiny"]:
                y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
                true=1024*y+x
            for k in methods:
                a,b=data[i,k][-2:]
                assert (a["phase"],b["phase"])==("forward","reverse")
                d=dict(product=p,id=r["id"],arm=k,alert=int(a["flag"]),called=int(a["called"]),
                    positive=int(r["label"]),tiny=int(r["tiny"]),forward=a["ms"],reverse=b["ms"],
                    cpu_ms=.5*(a["cpu_ms"]+b["cpu_ms"]),extra=max(a["above_mib"],b["above_mib"]),
                    peak=max(a["peak_mib"],b["peak_mib"]),reserved=max(a["reserved_mib"],b["reserved_mib"]),
                    full_queries=a["full_queries"],patches=a["patches"],dots=a["dots"],neighbor_queries=a["extra"],
                    reported=int(a["center"] is not None),side=a["side"],first=a["ix"][0],second=a["ix"][1])
                assert d["reported"]==d["alert"]
                if a["flag"]:
                    u,v=a["center"]
                    n=SUB*(a["side"]//14)
                    d.update(c1=u,c2=v)
                    if r["tiny"]:
                        if (n,u,v) not in cache:
                            cache[n,u,v]=covered([u,v],n,true,BUDGET)
                        for j,size in enumerate(BUDGET):
                            d["cover"+str(size)]=cache[n,u,v][j]/len(true)
                logs.append(d)
    assert pos==len(events) and len(logs)==len(methods)*506
    return summary,uuid,nobs,items,logs,setup


def group(logs,k,p):
    a=[r for r in logs if r["arm"]==k and (p=="all" or r["product"]==p)]
    d=summarize_arm(a,p)
    d["contract"]="alert"
    for size in BUDGET:
        d.pop("hit"+str(size),None)
    return d


def main():
    run=parents()[0]
    meta,uuid,nobs,items,logs,setup=audit(run)
    ks=meta["arms"]
    stats=[group(logs,k,"all") for k in ks]
    by=[group(logs,k,p) for p in P for k in ks]
    expected={r["arm"]:r for r in csv.DictReader(parent_file(meta["source"],"macro.csv").open())}
    adaptive={r["arm"]:r for r in csv.DictReader(parent_file(meta["reference"],"macro.csv").open())}
    for r in stats:
        k=r["arm"]
        for b in BUDGET:
            gold=adaptive[target(k,b)] if k in ADAPTIVE else expected[k]
            for key in ("micro","fp","tp","joint","half"):
                measured=key if key in ("micro","fp","tp") else key+str(b)
                expected_key=key if k in ADAPTIVE else measured
                assert r[measured]==int(gold[expected_key])
            for u in ("m14","roc05","auc_all","m14_cover","m14_hit","m14_half"):
                key=u if u in ("m14","roc05","auc_all") else u+str(b)
                r[key]=float(gold[u if k in ADAPTIVE else key])
            avg=float(gold["capture" if k in ADAPTIVE else "capture"+str(b)])
            assert np.isclose(avg,np.mean([v["capture"+str(b)] for v in by if v["arm"]==k]))
            r["macro_capture"+str(b)]=avg
    comp,scenario=paired(logs,items,ks,ADAPTIVE)
    for name,records in (("all",logs),("macro",stats),("by",by),("paired",comp),("scenario",scenario),("setup",setup)):
        table(name+".csv",records)
    dump_metrics([metric("DINO27c","six-dev",r["arm"],"mean_ms",r["mean_ms"],"ms","macro.csv") for r in stats])
    save("summary.json",dict(run=run,uuid=uuid,samples=nobs,family=meta["family"],arms=ks,source=meta["source"],
         fixed=meta["reference"],requests=len(logs),events=meta["total"],boundary=meta["boundary"],
         paired="Within this Run only. Pooled latency over forward and reverse. Quality once per workpiece."))


if __name__=="__main__":
    main()
