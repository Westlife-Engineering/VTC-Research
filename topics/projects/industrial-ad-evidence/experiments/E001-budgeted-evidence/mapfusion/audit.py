"""DINO23e independent paired accounting, including fixed-area localization.

Match every event and executed read to its product, ordered request and
original prediction. The labels and original masks enter evaluation only.
"""
from collections import defaultdict
import csv
import numpy as np
from accelerated.tail import bootstrap
from accelerated.verify import exclusive
from common import expired,save,parent_file,read_jsonl
from contrast.score import P
from evidence.verify import mask_pixels
from mapfusion.area import covered
from mapfusion.bench import LIST,PRE,POST,choose
from mapfusion.live import oracle
from scorecard import parents,read,table,dump_metrics,metric
from smalltower.service import TILES
from smalltower.stream import cycle
from smalltower.times import p95_samples
from smalltower.views import reference,design
from timing import stat

BASE="280b12.784b12f.r15.need"
TARGET="mean.shape50.positive"
EQUAL="mean.shape50.need"
BUDGET=(512,2048,8192)


def verify(v,i,k,old,base,mask,ref,rec):
    j=16+i
    inputs=[]
    if k in PRE:
        a=design()[k]
        d=old[k]
        call=j in d["call"]
        flag=d["scores"][j]>d["cut"]
        assert abs(v["cut"]-d["cut"])<2.e-4
        assert len(v["obs"])==int(call)+1
        for obs,view in zip(v["obs"],(a.x,a.y)):
            z,raw,where,work,rounds=obs
            value,ix=ref[view.side,12,view.method][rec["id"]]
            assert len(raw)==len(where)==len(work)==len(rounds)==1
            assert abs(raw[0]-value)<2.e-6 and where[0]==ix
            inputs.append((view.side,work[0],rounds[0],1))
        side=inputs[-1][0]
    else:
        score,report,mode=k.split(".")
        key=score+".bound"
        t=max(base[key+".s"][:16])
        x=base["x"][j]
        flag=base[key+".s"][j]>t
        gate=x-1.5<=t<x+1.5
        call=gate or (mode=="positive" and x>t) or mode=="all" or (mode=="uniform" and mask[i])
        assert v["required"]==gate and abs(v["cut"]-t)<2.e-4 and abs(v["head"]-x)<2.e-4
        assert v["first"]==base["first"][j].tolist()
        want={report}
        if score=="mean" and (gate or mode=="all"):
            want.add("high")
        assert set(v.get("tail",{}))==(want if call else set())
        assert ("score" in v)==(gate or mode=="all")
        if "score" in v:
            assert abs(v["score"]-base[key+".s"][j])<2.e-4
        for label,(val,where) in v.get("tail",{}).items():
            assert abs(val-base[label+".always.s"][j])<2.e-4 and where==base[label+".pos"][j].tolist()
        inputs.append((280,400,1,1))
        if call:
            inputs.append((784,v["work"],v["rounds"],len(want)))
        side=inputs[-1][0]
        ix=base[report+".pos"][j].tolist() if call else base["first"][j].tolist()
    assert (v["called"],v["flag"],v["ix"],v["side"])==(call,flag,ix,side)
    dots=work=patches=0
    for s,q,r,m in inputs:
        n=(s//14)**2
        tile=TILES[s]
        if tile:
            assert (q,r) in ((64*m,1),(320*m,2),(320*m+n,3))
        else:
            assert (q,r)==(n,1)
        dots+=8*n*(4*tile**2+q)
        work+=q
        patches+=n
    return dict(patches=patches,full_queries=work,dots=dots)


def scores(run):
    info=read(run)
    uuid,samples=exclusive(run)
    assert info["warm"]==10 and info["batch"]==1 and not info["probe"] and info["arms"]==list(LIST)
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["total"]==len(LIST)*1072
    ref=reference({int(side):job for side,job in read(info["control"])["index"].items()})
    off=0
    samples_by=[]
    data=defaultdict(list)
    outputs=[]
    setup=[]
    aligned={}
    for p in P:
        expired()
        rows,h,g,refs,before=oracle(info["parent"],p)
        old=read(info["control"],p+".json")
        assert old["ids"]==[r["id"] for r in rows+h]
        meta=read(run,p+".json")
        assert meta["refs"]==[r["id"] for r in refs] and meta["train"]==[r["id"] for r in rows[:16]]
        dev=rows[16:]
        assert meta["ids"]==[r["id"] for r in dev]
        mask=choose(p,before,rows)
        assert meta["forced"]==mask
        sample_ids=[r["id"] for r in dev]
        samples_by+=dev
        setup.append(dict(product=p,n=len(dev),resident_mib=meta["resident_mib"],
                     build_ms=meta["build"]["seconds"]*1000,fit_ms=meta["prep"]["seconds"]*1000,
                     prior_ms=meta["prior"]["seconds"]*1000,high_tile=meta["fit"]["b"]["tile"],
                     high_full_bytes=meta["fit"]["b"]["full_bytes"],high_tile_bytes=meta["fit"]["b"]["tiles_bytes"]))
        for phase,order,pos in cycle(dev,LIST,p):
            for k in order:
                for i in pos:
                    v=events[off];off+=1
                    assert (v["phase"],v["arm"],v["product"],v["index"],v["id"])==(phase,k,p,i,sample_ids[i])
                    counts=verify(v,i,k,old["records"],before,mask,ref,dev[i])
                    key=(k,sample_ids[i])
                    pred={name:v[name] for name in ("flag","ix","side","cut","called")}
                    assert aligned.setdefault(key,pred)==pred
                    assert v["ms"]>0 and v["cpu_ms"]>0 and np.isfinite(v["ms"])
                    data[p,k,i].append(dict(**v,**counts))
        assert sum(aligned[TARGET,j]["called"] for j in sample_ids)==sum(
            aligned["mean.shape50.uniform",j]["called"] for j in sample_ids)
        for i,r in enumerate(dev):
            cache={}
            if r["tiny"]:
                y,x=mask_pixels(r["mask_path"],r["mask_sha256"])
                true=1024*y+x
                assert len(true)==r["mask_pixels"]
            for arm in LIST:
                fwd,rev=data[p,arm,i][-2:]
                assert fwd["phase"]=="forward" and rev["phase"]=="reverse"
                n=fwd["side"]//14
                a,b=fwd["ix"]
                assert 0<=min(a,b)<max(a,b)<n*n
                value=dict(product=p,id=r["id"],arm=arm,positive=int(r["label"]),tiny=int(r["tiny"]),
                           alert=int(fwd["flag"]),called=int(fwd["called"]),a=a,b=b,side=fwd["side"],
                           forward=fwd["ms"],reverse=rev["ms"],extra=max(fwd["above_mib"],rev["above_mib"]),
                           peak=max(fwd["peak_mib"],rev["peak_mib"]),reserved=max(fwd["reserved_mib"],rev["reserved_mib"]),
                           patches=fwd["patches"],dots=fwd["dots"],full_queries=fwd["full_queries"])
                for q in ("patches","full_queries","dots"):
                    assert fwd[q]==rev[q]
                if r["tiny"]:
                    loc=(n,a,b)
                    if loc not in cache:
                        cache[loc]=covered([a,b],n,true,BUDGET)
                    for area,cnt in zip(BUDGET,cache[loc],strict=True):
                        value["cover"+str(area)]=cnt/len(true)
                outputs.append(value)
    assert off==len(events) and len(aligned)==len(outputs)==506*len(LIST)
    return info,uuid,samples,outputs,setup,samples_by


def summarize(d,who,budgets=BUDGET):
    k=d[0]["arm"]
    a=np.array([r["alert"] for r in d],bool)
    q=np.array([r["called"] for r in d],bool)
    pos=np.array([r["positive"] for r in d],bool)
    tiny=np.array([r["tiny"] for r in d],bool)
    ms=np.array([[r["forward"],r["reverse"]] for r in d])
    out=dict(arm=k,product=who,items=len(d),normal=(~pos).sum(),positive=pos.sum(),tiny=tiny.sum(),
             tp=a[pos].sum(),fp=a[~pos].sum(),micro=a[tiny].sum(),calls=q.sum(),normal_calls=q[~pos].sum(),
             positive_calls=q[pos].sum(),tiny_calls=q[tiny].sum(),
             **stat(ms.ravel()),neg_ms=ms[~pos].mean(),pos_ms=ms[pos].mean(),tiny_ms=ms[tiny].mean(),
             forward_ms=ms[:,0].mean(),reverse_ms=ms[:,1].mean(),
             peak=max(r["peak"] for r in d),extra=max(r["extra"] for r in d),reserved=max(r["reserved"] for r in d))
    for j in ("dots","full_queries","patches"):
        out[j]=np.mean([r[j] for r in d])
    for b in budgets:
        z=np.array([r.get("cover"+str(b),0.) for r in d])
        out.update({f"joint{b}":((z>0)&a).sum(),f"hit{b}":(z>0).sum(),
                    f"half{b}":((z>=.5)&a).sum(),f"capture{b}":(z[tiny]*a[tiny]).mean()})
    return out


def paired(outputs,items,arms=LIST,refs=(BASE,EQUAL,TARGET)):
    count=bootstrap(items)
    tiny=np.array([r["tiny"] for r in items],bool)
    pos=np.array([r["label"] for r in items],bool)
    vals={}
    scenarios=[]
    for k in arms:
        rows=[r for r in outputs if r["arm"]==k]
        assert [r["id"] for r in rows]==[r["id"] for r in items]
        x=np.array([[r["forward"],r["reverse"]] for r in rows])
        a=np.array([r["alert"] for r in rows],bool)
        q=np.array([r["called"] for r in rows])
        z=np.array([r.get("cover2048",0.) for r in rows])
        vals[k]=dict(ms=x.mean(),mean=count@x.mean(1)/len(x),p95=np.percentile(x,95),tail=p95_samples(x,count),
                    joint=a&(z>0),half=a&(z>=.5),micro=a&tiny,fp=a&~pos)
        for rate in (0.,.01,.05,.5,1.):
            w=np.zeros(len(x))
            for p in P:
                s=np.array([r["product"]==p for r in items])
                for y,pr in ((pos,rate),(~pos,1.-rate)):
                    u=s&y
                    w[u]=pr/(len(P)*u.sum())
            idx=np.argsort(x.ravel())
            wt=np.repeat(w*.5,2)[idx]
            cdf=np.cumsum(wt)
            assert np.isclose(cdf[-1],1.)
            scenarios.append(dict(arm=k,prevalence=rate,mean_ms=w@x.mean(1),p95_ms=x.ravel()[idx[np.searchsorted(cdf,.95-1.e-12)]],
                                  calls=w@q,alert=w@a))
    pairs=[]
    for ref in refs:
        r=vals[ref]
        for k,v in vals.items():
            if k==ref:
                continue
            d=dict(arm=k,ref=ref,mean=v["ms"]-r["ms"],p95=v["p95"]-r["p95"])
            for x in ("mean","tail"):
                d[x+"_lo"],d[x+"_hi"]=np.percentile(v[x]-r[x],[2.5,97.5])
            for j in ("joint","half","micro","fp"):
                diff=v[j].astype(int)-r[j].astype(int)
                d[j+"_up"]=(diff>0).sum()
                d[j+"_down"]=(diff<0).sum()
                d[j+"_lo"],d[j+"_hi"]=np.percentile(count@diff,[2.5,97.5])
            pairs.append(d)
    return pairs,scenarios


def main():
    run=parents()[0]
    info,uuid,n,rows,setup,items=scores(run)
    by=[summarize([r for r in rows if r["product"]==p and r["arm"]==k],p) for p in P for k in LIST]
    allstat=[summarize([r for r in rows if r["arm"]==k],"all") for k in LIST]
    with parent_file(info["report"],"macro.csv").open() as f:
        expected={r["arm"]:r for r in csv.DictReader(f)}
    for row in allstat:
        k=row["arm"]
        if k.startswith("mean.") and not k.endswith("uniform"):
            for b in BUDGET:
                d=expected[k.split(".",1)[1]+".a"+str(b)]
                for item,old in ((f"joint{b}","joint"),(f"half{b}","half"),("normal_calls","normal_calls"),("calls","calls")):
                    assert row[item]==float(d[old]),(k,item,row[item],d[old])
    pairs,scenarios=paired(rows,items)
    for name,r in (("all",rows),("macro",allstat),("by",by),("paired",pairs),("scenario",scenarios),("setup",setup)):
        table(name+".csv",r)
    dump_metrics([metric("DINO23e","six-dev",r["arm"],"mean_ms",r["mean_ms"],"ms","macro.csv") for r in allstat])
    save("summary.json",dict(source=run,uuid=uuid,occupancy_samples=n,arms=len(LIST),events=info["total"],
         requests=len(rows),warm=6*10*len(LIST),scope=info["scope"],batch=1,budget=BUDGET,
         note="Counts on distinct items, times over forward and reverse. CIs resample workpieces within product and outcome.",
         scenario="Equal product mass and a common within-product prevalence. Hypothetical mixture of measured service times."))


if __name__=="__main__":
    main()
