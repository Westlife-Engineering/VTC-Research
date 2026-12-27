"""C17d. Regress every read and reroll the threshold on frozen development coordinates."""
import numpy as np
import csv
from collections import defaultdict
from common import OUT,expired,save,parent_file,read_jsonl
from accelerated.verify import exclusive
from mapfusion.live import oracle
from mapfusion.audit import paired
from scorecard import read,table,parents
from smalltower.stream import cycle
from subpatch.online import expected,actual,FIXED
from subpatch.service import labels,desired
from subpatch.check_service import replay,evaluate,brief
from subpatch.check_live import verify
from semanticpair.fair_live import ARMS,P,FIX,SUB

REFS=("need.mix.early","588b12f.ray.all","588b12f.old.all","wide.old.early","784b12f.old.all")


def view(k):
    name,method,_=k.split(".")
    return (name if name in FIX else "shape50."+name)+"."+method


def arrange(p,job,rows,loc):
    with np.load(parent_file(job,p+".npz")) as f:
        assert f["ids"].tolist()==[r["id"] for r in rows[16:]]
        for name in (*FIX,"shape50"):
            old=loc[name+".VH.ix"]
            np.testing.assert_array_equal(old[16:len(rows)],f[name+".old"])
            for method in ("old","ray","mix","top"):
                z=old.copy()
                if name!="shape50":
                    z[16:len(rows)]=f[name+"."+method]
                loc[name+"."+method+".ix"]=z


def main():
    run,score=parents()[:2]
    uuid,samples=exclusive(run)
    info=read(run)
    assert not info["pilot"] and info["arms"]==list(ARMS)
    job=info["job"]
    fixed=read(job)["fixed"]
    cfg=read(info["frozen"])
    assert read(score)["source"]==info["frozen"]
    with parent_file(score,"by.csv").open() as f:
        score_by={(v["product"],v["arm"]):v for v in csv.DictReader(f)}
    keys={k:view(k) for k in ARMS}
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["checks"]==len(ARMS)*1072
    idx=0;summary=[];by=[];trials=[];items=[];setup=[]
    for p in P:
        expired()
        rows,h,g,refs,pre=oracle(read(fixed)["prior"],p)
        dev=rows[16:]
        items+=dev
        meta=read(run,p+".json")
        assert meta["ids"]==[r["id"] for r in dev] and meta["train"]==[r["id"] for r in rows[:16]]
        assert meta["refs"]==[r["id"] for r in refs]
        setup.append(dict(product=p,build_ms=meta["build"]["seconds"]*1000,fit_ms=meta["fit"]["seconds"]*1000,
                      resident=meta["resident_mib"]))
        ref,loc=labels(job,info["cheap"],p)
        arrange(p,info["frozen"],rows,loc)
        plans=replay(p,ref,g,dev,keys.values())
        checked={};obs=defaultdict(list)
        for phase,order,indices in cycle(dev,ARMS,p):
            for arm in order:
                stage,method=keys[arm].rsplit(".",1)
                alarm,call,tag,_=plans[stage]
                for i in indices:
                    r=events[idx];idx+=1
                    assert (r["product"],r["id"],r["phase"],r["index"],r["arm"])==(p,dev[i]["id"],phase,i,arm)
                    assert r["ms"]>0 and r["cpu_ms"]>0 and np.isfinite(r["ms"])
                    j=i+16
                    assert r["flag"]==alarm[0,j] and r["called"]==call[0,j]
                    base=stage if stage in FIXED else tag+(".positive" if r["called"] else ".need")
                    truth=desired(base+"."+method,j,ref,loc)
                    assert actual(r)==truth
                    # Original detector fields are identical. The displayed center was checked above.
                    u=dict(r,arm=base+".alert",center=expected(ref,base+".alert",j)[-1])
                    counts=verify(u,j,ref,pre,meta["setup"])
                    n=r["side"]//14
                    a,b=r["ix"]
                    far=((a//n-b//n)**2+(a%n-b%n)**2)*1024**2>(n*100)**2
                    used=method if r["flag"] and not r["called"] else "old"
                    if used=="mix":
                        used="ray" if far else "top"
                    if used=="ray" and not far:
                        used="old"
                    assert r["paid"]==9*int(n>20 and used!="old")
                    counts["dots"]+=8*n*n*r["paid"]
                    counts["full_queries"]+=r["paid"]
                    assert r["method"]==used and r["added_neighborhood"]==9*(used!="old")
                    if used!="old":
                        y,x=divmod(r["center"][1],SUB*n)
                        assert r["neighbor"]==(y//SUB)*n+x//SUB
                    assert r["site_reads"]==2*int(r["flag"])+2*int(used in ("ray","away"))
                    v={k:x for k,x in r.items() if k not in ("peak_mib","above_mib","reserved_mib","ms","cpu_ms","phase")}
                    assert v==checked.setdefault((arm,i),v)
                    obs[i,arm].append(dict(**r,**counts))
        metrics,ratios=evaluate(p,keys.values(),rows,g,loc,plans)
        for i,item in enumerate(dev):
            for arm in ARMS:
                a,b=obs[i,arm][-2:]
                assert a["phase"]=="forward" and b["phase"]=="reverse"
                out=dict(product=p,id=item["id"],arm=arm,alert=int(a["flag"]),called=int(a["called"]),
                    positive=int(item["label"]),tiny=int(item["tiny"]),forward=a["ms"],reverse=b["ms"],
                    cpu_ms=.5*(a["cpu_ms"]+b["cpu_ms"]),extra=max(a["above_mib"],b["above_mib"]),
                    peak=max(a["peak_mib"],b["peak_mib"]),reserved=max(a["reserved_mib"],b["reserved_mib"]),
                    full_queries=a["full_queries"],patches=a["patches"],dots=a["dots"],neighbor_queries=a["extra"]+a["paid"],
                    reported=int(a["flag"]),changed=a["neighbor"] is not None,read_sites=a["site_reads"],
                    extra_low=a["added_neighborhood"]-a["paid"],paid=a["paid"],side=a["side"])
                if a["flag"] and item["tiny"]:
                    out.update(dict(zip(("cover512","cover2048"),ratios[keys[arm]][i],strict=True)))
                trials.append(out)
        for arm in ARMS:
            v=brief([r for r in trials if r["product"]==p and r["arm"]==arm],p)
            match=score_by[p,arm]
            for field,col in (("fp","fp"),("micro","alert"),("joint2048","hit"),("half2048","half"),
                              ("capture2048","cover"),("half512","half512"),("calls","calls")):
                assert abs(v[field]-float(match[col]))<1.e-12,(p,arm,field)
            assert abs(metrics[keys[arm]]["m14_half2048"]-float(match["m14"]))<1.e-12
            by.append(dict(**v,**metrics[keys[arm]]))
        print(p,idx,flush=True)
    assert idx==len(events)
    for arm in ARMS:
        log=[r for r in trials if r["arm"]==arm]
        d=brief(log,"all")
        for k in metrics[keys[arm]]:
            d[k]=np.mean([a[k] for a in by if a["arm"]==arm])
        d["replaced"]=sum(r["changed"] for r in log)
        d["paid"]=np.mean([r["paid"] for r in log])
        d["extra_low"]=np.mean([r["extra_low"] for r in log])
        d["read_sites"]=np.mean([r["read_sites"] for r in log])
        summary.append(d)
        print(arm,*(round(d[k],4) for k in ("calls","replaced","half2048","m14_half2048","mean_ms","p95_ms")))
    pairs,scenarios=paired(trials,items,ARMS,REFS)
    for name,rows in (("timing",summary),("by",by),("trials",trials),("pairs",pairs),("scenarios",scenarios),("setup",setup)):
        table(name+".csv",rows)
    save("summary.json",dict(source=run,checks=len(events),uuid=uuid,samples=samples,n=len(items),arms=ARMS))

if __name__=="__main__":
    main()
