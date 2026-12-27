"""DINO29f3. Verify the measured RGB service against independently dense, grouped FP32 evidence."""
from collections import defaultdict
import numpy as np
from accelerated.verify import exclusive
from common import expired,save,parent_file,read_jsonl
from contrast.score import P
from evidence.verify import groups,mask_pixels
from frontier.quality import measure
from mapfusion.area import covered
from mapfusion.audit import paired,summarize
from mapfusion.subpixel import SUB
from reservoir.distances import extension
from reservoir.live import variants,truth,validate,sources,STEP
from scorecard import parents,read,table,metric,dump_metrics
from smalltower.stream import cycle
from subpatch.fixed import BUDGET


def check_work(v,setting):
    side,size,mode=setting
    assert not v["called"] and (v["side"],v["size"])==(side,size)
    n=(side//14)**2
    tiled=mode in ("cell","tile")
    fast=mode in ("witness","hybrid")
    approx=128 if fast else 0
    extra=0
    tile=STEP[side] if mode=="tile" else int(tiled or fast)
    if fast and v["recovered"]:
        extra=STEP[side] if mode=="hybrid" else 1
    assert (tile,approx,extra,bool(extra))==(v["tile"],v["approx"],v["recovery_tile"],v["recovered"])
    if tiled or extra:
        work,full={1:(64,False),2:(320,False),3:(320+n,True)}[v["rounds"]]
        work+=18*(int(v["flag"])+int(fast))
    elif fast:
        assert v["rounds"]==0
        work,full=18,False
    else:
        assert mode in ("group","direct") and v["rounds"]==1
        work,full=n,True
    dots=n*size*(work+approx+4*(tile**2+extra**2))+approx
    assert (work,dots,full)==(v["work"],v["dots"],v["full"])
    return dict(patches=n,full_queries=work,dots=dots,fp16_queries=approx,
                recovered=int(bool(extra)),fallback_full=int(full and tile>0),full=int(full),
                rounds=v["rounds"],local_dots=4*n*size*(tile**2+extra**2))


def evidence(target,rows,g):
    tiny=g["pos"][g["tiny"][g["pos"]]]
    masks=[]
    for i in tiny:
        y,x=mask_pixels(rows[i]["mask_path"],rows[i]["mask_sha256"])
        masks.append(1024*y+x)
        assert len(x)==rows[i]["mask_pixels"]>0
    sizes=np.array(list(map(len,masks)))
    stats={}
    ratios={}
    for u,(s,_,loc) in target.items():
        areas=np.stack([covered(pair,u[0]//14*SUB,mask,BUDGET) for pair,mask in zip(loc[tiny],masks,strict=True)])
        stats[u]=measure(s,g,rows,tiny,sizes,areas)
        ratios[u]={int(i)-16:v for i,v in zip(tiny,areas/sizes[:,None],strict=True)}
    return stats,ratios


def records(events,off,dev,keys,p,verify):
    seen={}
    pairs=defaultdict(list)
    for phase,order,pos in cycle(dev,keys,p):
        for k in order:
            for i in pos:
                v=events[off];off+=1
                assert (v["product"],v["id"],v["index"],v["arm"],v["phase"])==(p,dev[i]["id"],i,k,phase)
                assert v["ms"]>0 and v["cpu_ms"]>0 and np.isfinite(v["ms"])
                counts=verify(k,v,i)
                pred={q:x for q,x in v.items() if q not in ("peak_mib","above_mib","reserved_mib","ms","cpu_ms","phase")}
                assert pred==seen.setdefault((i,k),pred)
                assert all(v[key]==counts[key] for key in counts.keys() & v.keys())
                pairs[k,i].append(v|counts)
    assert len(seen)==len(dev)*len(keys)
    return off,pairs


def logentry(p,r,k,events,fraction):
    a,b=events[-2:]
    assert a["phase"]=="forward" and b["phase"]=="reverse"
    assert (a["center"] is not None)==a["flag"]
    item=dict(product=p,id=r["id"],arm=k,alert=int(a["flag"]),called=int(a["called"]),
        positive=int(r["label"]),tiny=int(r["tiny"]),forward=a["ms"],reverse=b["ms"],
        cpu_ms=.5*(a["cpu_ms"]+b["cpu_ms"]),extra=max(a["above_mib"],b["above_mib"]),
        peak=max(a["peak_mib"],b["peak_mib"]),reserved=max(a["reserved_mib"],b["reserved_mib"]),
        reported=int(a["flag"]),side=a["side"],first=a["ix"][0],second=a["ix"][1],size=a["size"])
    for q in ("patches","full_queries","dots","local_dots","fp16_queries","recovered","rounds","fallback_full","full"):
        item[q]=a[q]
    if a["flag"]:
        u,v=a["center"]
        n=SUB*(a["side"]//14)
        assert 0<=min(u,v)<max(u,v)<n*n
        item.update(c1=u,c2=v)
        if r["tiny"]:
            for size,ratio in zip(BUDGET,fraction,strict=True):
                item["cover"+str(size)]=ratio
    return item


def brief(d,p):
    u=summarize(d,p,BUDGET)
    ms=np.asarray([[r["forward"],r["reverse"]] for r in d])
    u["p99_ms"]=np.percentile(ms,99)
    for q in ("reported","recovered","fallback_full","full"):
        u[q]=sum(v[q] for v in d)
    for q in ("fp16_queries","rounds","local_dots","cpu_ms"):
        u[q]=np.mean([v[q] for v in d])
    for a in BUDGET:
        assert u.pop("hit"+str(a))==u["joint"+str(a)]
    return u


def results(node,run,info,uuid,nobs,items,logs,hardware,measures,refs,delivery=None):
    keys=info["keys"]
    assert len(logs)==506*len(keys)
    rows=[brief([a for a in logs if a["arm"]==k],"all") for k in keys]
    by=[brief([a for a in logs if a["arm"]==k and a["product"]==p],p) for p in P for k in keys]
    for r in by:
        for k,v in measures[r["product"]][r["arm"]].items():
            if k in r:
                if k!="n":
                    assert np.isclose(r[k],v),(k,r[k],v)
            elif k.startswith(("m14","roc","win","tie","auc","cut")):
                r[k]=v
    for r in rows:
        pick=[v for v in by if v["arm"]==r["arm"]]
        assert len(pick)==len(P)
        for k in pick[0]:
            if k.startswith(("m14","roc","auc","capture")):
                r[("macro_" if k.startswith("capture") else "")+k]=np.mean([v[k] for v in pick])
            elif k in ("win","tie"):
                r[k]=sum(v[k] for v in pick)
    comparison,scenarios=paired(logs,items,keys,refs)
    for name,data in (("all",logs),("macro",rows),("by",by),("paired",comparison),("scenario",scenarios),("setup",hardware)):
        table(name+".csv",data)
    dump_metrics([metric(node,"six-dev",r["arm"],"mean_ms",r["mean_ms"],"ms","macro.csv") for r in rows])
    save("summary.json",dict(source=run,uuid=uuid,samples=nobs,batch=1,events=info["events"],requests=len(logs),
        arms=len(keys),preheated=10,areas=BUDGET,boundary=info["boundary"],comparators=refs,
        capture="Pooled over 213 tiny. Macro capture and m14 equally weight products. Negatives return no center.",
        note=delivery or "Includes center prediction. Excludes the pixel-set materialization and human review. Shared process peak.",
        work="Full queries count FP32 global rows. Dots include local, FP16 and nominated keys. Full fallback excludes intended dense."))


def main():
    run=parents()[0]
    uuid,nobs=exclusive(run)
    info=read(run)
    opts=variants()
    keys=tuple(opts)
    assert not info["probe"] and list(keys)==info["keys"] and info["batch"]==1 and info["warm"]==10
    assert {k:list(v) for k,v in opts.items()}==info["options"]
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==len(keys)*1072
    items=[];logs=[];hardware=[];measures={}
    off=0
    index=sources(info["source"])
    for p in P:
        expired()
        rows,h,g,old=groups(p)
        refs=old+extension(info["pool"],p)
        dev=rows[16:]
        meta=read(run,p+".json")
        ids=[r["id"] for r in rows+h]
        assert meta["ids"]==ids[16:len(rows)] and meta["refs"]==[r["id"] for r in refs] and meta["train"]==ids[:16]
        target=truth(index,p,ids,meta["refs"])
        for (side,size),u in target.items():
            np.testing.assert_array_equal(meta["setup"][f"{side}.{size}"],u[0][:16])
        hardware.append(dict(product=p,resident_mib=meta["resident_mib"],fit_ms=1000*meta["fit"]["seconds"],
              build_ms=1000*meta["build"]["seconds"],**{"pack_"+k:t for k,t in meta["packs"].items()}))
        def verify(k,v,i):
            validate(v,target,i+16)
            return check_work(v,opts[k])
        off,data=records(events,off,dev,keys,p,verify)
        items+=dev
        stats,ratios=evidence(target,rows,g)
        measures[p]={k:stats[v[:2]] for k,v in opts.items()}
        for i,r in enumerate(dev):
            for k in keys:
                logs.append(logentry(p,r,k,data[k,i],ratios[opts[k][:2]].get(i)))
        print(p,off,flush=True)
    assert off==len(events)
    results("DINO29f3",run,info,uuid,nobs,items,logs,hardware,measures,
            ("s588.n8.tile","s588.n64.hybrid","s784.n64.hybrid"))


if __name__=="__main__":
    main()
