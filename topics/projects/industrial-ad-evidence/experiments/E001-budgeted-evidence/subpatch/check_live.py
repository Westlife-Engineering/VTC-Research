"""DINO26c2. Reconcile alert, coordinate, measured queries and original pixels."""
import csv
from collections import defaultdict
import numpy as np
from accelerated.verify import exclusive
from common import expired,save,parent_file,read_jsonl
from contrast.score import P
from evidence.verify import mask_pixels
from mapfusion.area import covered
from mapfusion.audit import paired,summarize
from mapfusion.live import oracle
from mapfusion.subpixel import SUB
from scorecard import parents,read,table,metric,dump_metrics
from smalltower.stream import cycle
from smalltower.service import TILES
from subpatch.fixed import BUDGET
from subpatch.online import ARMS,FIXED,LENGTH,expected,actual

REFS=("shape50.need","shape50.positive","shape50.need.alert","shape50.positive.alert")


def target(arm,a):
    method="zero" if arm.endswith(".raw") else "median"
    name=arm.removesuffix(".alert").removesuffix(".raw")
    if name in FIXED:
        return f"{name}.fixed.{name}.{method}.a{a}"
    report,mode=name.split(".")
    return f"mean.{mode}.{report}.{method}.a{a}"


def verify(v,i,ref,pre,setup):
    arm=v["arm"]
    assert actual(v)==expected(ref,arm,i)
    name=arm.removesuffix(".alert").removesuffix(".raw")
    side=v["side"]
    n=(side//14)**2
    tile=TILES[side]
    extra=0
    if tile and v["center"] is not None and not arm.endswith(".raw"):
        extra=LENGTH[side]
    assert v["extra"]==extra
    if name in FIXED:
        z=np.asarray(setup["direct"][name])
        assert v["cut"]==max(z)
        assert abs((v["score"]-z.mean())/z.std()-ref[name+".score"][i])<2.e-4
        inputs=[(side,v["work"],v["rounds"],extra,1)]
    else:
        report,mode=name.split(".")
        s=pre["mean.bound.s"]
        x=pre["x"][i]
        t=max(s[:16])
        required=x-1.5<=t<x+1.5
        assert abs(v["cut"]-t)<2.e-4 and abs(v["head"]-x)<2.e-4
        assert v["required"]==required and v["first"]==pre["first"][i].tolist()
        tail={report} if v["called"] else set()
        if required or mode=="all":
            tail.add("high")
        assert set(v.get("tail",{}))==tail
        assert ("score" in v)==("high" in tail)
        if "score" in v:
            assert abs(v["score"]-s[i])<2.e-4
        for key,(value,pair) in v.get("tail",{}).items():
            assert pair==pre[key+".pos"][i].tolist()
            assert abs(value-pre[key+".always.s"][i])<2.e-4
        inputs=[(280,400,1,0,1)]
        if v["called"]:
            inputs.append((784,v["work"],v["rounds"],extra,len(tail)))
        else:
            assert (v["work"],v["rounds"])==(0,0)
    dots=patches=work=0
    for side,q,rd,ex,m in inputs:
        count=(side//14)**2
        step=TILES[side]
        if step:
            assert (q,rd) in ((64*m,1),(320*m,2),(320*m+count,3))
        else:
            assert (q,rd)==(count,1) and not ex
        dots+=8*count*(step**2*4+q+ex)
        patches+=count
        work+=q+ex
    return dict(patches=patches,dots=dots,full_queries=work)


def score(run):
    uuid,nobs=exclusive(run)
    info=read(run)
    fixed=info["reference"]
    assert not info["probe"] and info["arms"]==list(ARMS) and info["batch"]==1
    assert info["length"]=={str(k):v for k,v in LENGTH.items()}
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["total"]==len(ARMS)*1072
    data=defaultdict(list)
    items=[];logs=[];hardware=[]
    off=0
    for p in P:
        expired()
        rows,h,g,refs,pre=oracle(read(fixed)["prior"],p)
        dev=rows[16:]
        ids=[r["id"] for r in dev]
        assert read(fixed,p+".json")["ids"]==[r["id"] for r in rows+h]
        meta=read(run,p+".json")
        assert meta["ids"]==ids and meta["refs"]==[r["id"] for r in refs]
        assert meta["train"]==[r["id"] for r in rows[:16]]
        with np.load(parent_file(fixed,p+".npz")) as f:
            ref={k:f[k] for k in f.files}
        for k,z in meta["setup"]["direct"].items():
            np.testing.assert_allclose((np.array(z)-np.mean(z))/np.std(z),ref[k+".score"][:16],atol=2.e-4,rtol=0)
        hardware.append(dict(product=p,resident_mib=meta["resident_mib"],
            fit_ms=1000*meta["fit"]["seconds"],build_ms=1000*meta["build"]["seconds"]))
        items+=dev
        seen={}
        for phase,order,pos in cycle(dev,ARMS,p):
            for k in order:
                for i in pos:
                    v=events[off];off+=1
                    assert (v["product"],v["id"],v["index"],v["arm"],v["phase"])==(p,ids[i],i,k,phase)
                    assert v["ms"]>0 and v["cpu_ms"]>0 and np.isfinite(v["ms"])
                    c=verify(v,i+16,ref,pre,meta["setup"])
                    pred={q:value for q,value in v.items() if q not in ("peak_mib","above_mib","reserved_mib","ms","cpu_ms","phase")}
                    assert pred==seen.setdefault((i,k),pred)
                    data[p,k,i].append(dict(**v,**c))
        for i,r in enumerate(dev):
            cache={}
            if r["tiny"]:
                y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
                true=y*1024+x
                j=np.flatnonzero(ref["tiny"]==i+16).item()
                assert len(true)==ref["sizes"][j]
            for k in ARMS:
                a,b=data[p,k,i][-2:]
                assert a["phase"]=="forward" and b["phase"]=="reverse"
                item=dict(product=p,id=r["id"],arm=k,alert=int(a["flag"]),called=int(a["called"]),
                    positive=int(r["label"]),tiny=int(r["tiny"]),forward=a["ms"],reverse=b["ms"],
                    cpu_ms=.5*(a["cpu_ms"]+b["cpu_ms"]),extra=max(a["above_mib"],b["above_mib"]),
                    peak=max(a["peak_mib"],b["peak_mib"]),reserved=max(a["reserved_mib"],b["reserved_mib"]),
                    full_queries=a["full_queries"],patches=a["patches"],dots=a["dots"],neighbor_queries=a["extra"],
                    reported=int(a["center"] is not None),side=a["side"],first=a["ix"][0],second=a["ix"][1])
                if k.endswith(".alert"):
                    base=data[p,k.removesuffix(".alert"),i][-2]
                    for key in ("flag","called","ix","side","work","rounds"):
                        assert a[key]==base[key]
                    assert a["center"]==(base["center"] if a["flag"] else None)
                if a["center"] is not None:
                    u,v=a["center"]
                    n=SUB*(a["side"]//14)
                    assert 0<=min(u,v)<max(u,v)<n*n
                    item.update(c1=u,c2=v)
                    if r["tiny"]:
                        z=(n,u,v)
                        if z not in cache:
                            cache[z]=covered([u,v],n,true,BUDGET)
                        tag=k.removesuffix(".alert").removesuffix(".raw").split(".")[0]
                        if n==20*SUB:
                            tag="280b12"
                        method="zero" if k.endswith(".raw") else "median"
                        assert np.array_equal(cache[z],ref[f"{tag}.{method}.area"][j])
                        for size,cnt in zip(BUDGET,cache[z],strict=True):
                            item["cover"+str(size)]=cnt/len(true)
                logs.append(item)
    assert off==len(events) and len(logs)==506*len(ARMS)
    return info,uuid,nobs,items,logs,hardware


def summarize_arm(records,p):
    d=summarize(records,p,BUDGET)
    d["contract"]="alert" if d["arm"].endswith(".alert") else "all"
    d["reported"]=sum(r["reported"] for r in records)
    d["neighbor_queries"]=np.mean([r["neighbor_queries"] for r in records])
    d["process_ms"]=np.mean([r["cpu_ms"] for r in records])
    if d["contract"]=="alert":
        for b in BUDGET:
            d.pop("hit"+str(b))
    return d


def main():
    run=parents()[0]
    info,uuid,nobs,items,logs,hardware=score(run)
    rows=[summarize_arm([a for a in logs if a["arm"]==k],"all") for k in ARMS]
    by=[summarize_arm([a for a in logs if a["arm"]==k and a["product"]==p],p) for p in P for k in ARMS]
    truth={r["arm"]:r for r in csv.DictReader(parent_file(info["reference"],"macro.csv").open())}
    for r in rows:
        for b in BUDGET:
            expected_row=truth[target(r["arm"],b)]
            for key in ("micro","normal_calls","calls","tp","fp","joint","half"):
                assert r[key+str(b) if key in ("joint","half") else key]==int(expected_row[key])
            for key in ("m14_cover","m14_hit","m14_half","capture"):
                name=("macro_capture" if key=="capture" else key)+str(b)
                r[name]=float(expected_row[key])
                if key=="capture":
                    emp=np.mean([v["capture"+str(b)] for v in by if v["arm"]==r["arm"]])
                    assert np.isclose(emp,r[name])
    comparison,scenarios=paired(logs,items,ARMS,REFS)
    for name,data in (("all",logs),("macro",rows),("by",by),("paired",comparison),("scenario",scenarios),("setup",hardware)):
        table(name+".csv",data)
    dump_metrics([metric("DINO26c2","six-dev",r["arm"],"mean_ms",r["mean_ms"],"ms","macro.csv") for r in rows])
    save("summary.json",dict(source=run,uuid=uuid,samples=nobs,batch=1,events=info["total"],requests=len(logs),
        arms=len(ARMS),preheated=10,areas=BUDGET,boundary=info["boundary"],
        capture="Pooled over 213 tiny. macro_capture and m14 equal weight over six products. Negative .alert returns no center.",
        note="Time includes center prediction, excludes downstream pixel-set materialization and review."))


if __name__=="__main__":
    main()
