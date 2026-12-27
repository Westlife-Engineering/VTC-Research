"""DINO26b6 / d2. Audit full execution and previously unreported rolled-cutoff localization."""
import csv
from collections import defaultdict
import numpy as np
from accelerated.verify import exclusive
from common import OUT,expired,save,parent_file,read_jsonl,sha
from contrast.score import P
from evidence.verify import mask_pixels
from mapfusion.area import covered
from mapfusion.audit import paired,summarize
from mapfusion.live import oracle
from mapfusion.subpixel import SUB
from scorecard import parents,read,table,metric,dump_metrics
from smalltower.stream import cycle
from smalltower.pairs import gate,cutoff_law
from subpatch.fixed import BUDGET
from subpatch.online import FIXED,expected,actual
from subpatch.check_live import verify
from subpatch.service import labels,desired,designs
from subpatch.selective import designs as policies
from subpatch.transfer import fetch


def replay(p,ref,g,dev,keys):
    """Independently apply every policy at every order statistic."""
    x=ref["280b12.score"]
    a=fetch(ref,"280b12",20)
    y,z=np.divmod(a,20)
    radius=np.hypot(y[:,1]-y[:,0],z[:,1]-z[:,0])*1024/20
    choices={}
    for stage in dict.fromkeys(k.rsplit(".",1)[0] for k in keys):
        fixed=stage in FIXED
        tag,mode=(stage,"fixed") if fixed else stage.split(".")
        s=ref[(tag if fixed else "mean")+".score"]
        sample,mass=cutoff_law(s[g["neg"]])
        cuts=np.r_[max(s[:16]),sample][:,None]
        if fixed:
            call=np.zeros((len(cuts),len(s)),bool)
        else:
            call=gate(x,cuts,"r15")
            early=x-1.5>cuts
            if mode=="positive":
                call|=early
            elif mode in ("wide","wider"):
                call|=early&(radius>(100. if mode=="wide" else 200.))
            elif mode.startswith("draw"):
                j=int(mode[-1])
                order=sorted(range(len(dev)),key=lambda i:sha(f"D26d2/v1/{p}/{j}/{i}".encode()))
                ix=np.asarray(order)+16
                for i,row in enumerate(early):
                    available=ix[row[ix]]
                    k=np.sum(radius[available]>100)
                    call[i,available[:k]]=True
            else:
                assert mode=="need"
        choices[stage]=(s>cuts,call,tag,mass)
    return choices


def evaluate(p,keys,rows,g,loc,choices):
    """Recompute the two-center exact areas directly from coordinates and masks."""
    tiny=g["pos"][g["tiny"][g["pos"]]]
    masks=[]
    for i in tiny:
        y,x=mask_pixels(rows[i]["mask_path"],rows[i]["mask_sha256"])
        masks.append(1024*y+x)
        assert len(x)==rows[i]["mask_pixels"]>0
    sizes=np.array(list(map(len,masks)))
    cache={}
    def area(tag,method):
        if (tag,method) not in cache:
            n=SUB*(int(tag[:3])//14 if tag in FIXED else 56)
            ix=loc[tag+"."+method+".ix"][tiny]
            cache[tag,method]=np.stack([covered(pair,n,mask,BUDGET) for mask,pair in zip(masks,ix,strict=True)])
        return cache[tag,method]
    estimates={}
    ratios={}
    for key in keys:
        expired()
        stage,method=key.rsplit(".",1)
        alarm,call,tag,mass=choices[stage]
        low=tag if tag in FIXED else "280b12"
        value=np.where(call[:,tiny,None],area(tag,method),area(low,method))
        hit=alarm[:,tiny,None]&(value>0)
        half=alarm[:,tiny,None]&(2*value>=sizes[:,None])
        coverage=alarm[:,tiny,None]*value/sizes[:,None]
        ratios[key]={int(i)-16:val for i,val in zip(tiny,coverage[0],strict=True)}
        pro={}
        for k,x in (("hit",hit),("half",half),("cover",coverage)):
            prob=mass@x[1:].mean(1)
            for b,u in zip(BUDGET,prob,strict=True):
                pro["m14_"+k+str(b)]=u
        estimates[key]=pro
    np.savez_compressed(OUT/(p+".areas.npz"),**{k+"."+j:v for (k,j),v in cache.items()})
    return estimates,ratios


def score(run):
    uuid,nobs=exclusive(run)
    info=read(run)
    job=info["source"]
    fixed=read(job)["fixed"]
    keys=(policies if "selector" in info else designs)(info["group"])
    assert not info["probe"] and list(keys)==info["keys"] and info["batch"]==1 and info["warm"]==10
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==len(keys)*1072
    items=[];logs=[];hardware=[];measures={}
    off=0
    for p in P:
        expired()
        rows,h,g,refs,pre=oracle(read(fixed)["prior"],p)
        dev=rows[16:]
        ids=[r["id"] for r in dev]
        assert read(fixed,p+".json")["ids"]==read(job,p+".json")["ids"]==[r["id"] for r in rows+h]
        meta=read(run,p+".json")
        assert meta["ids"]==ids and meta["refs"]==[r["id"] for r in refs]
        assert meta["train"]==[r["id"] for r in rows[:16]]
        ref,loc=labels(job,info["cheap"],p)
        for k,z in meta["setup"]["direct"].items():
            np.testing.assert_allclose((np.array(z)-np.mean(z))/np.std(z),ref[k+".score"][:16],atol=2.e-4,rtol=0)
        hardware.append(dict(product=p,resident_mib=meta["resident_mib"],
            fit_ms=1000*meta["fit"]["seconds"],build_ms=1000*meta["build"]["seconds"]))
        choices=replay(p,ref,g,dev,keys)
        items+=dev
        seen={}
        data=defaultdict(list)
        for phase,order,pos in cycle(dev,keys,p):
            for k in order:
                stage,method=k.rsplit(".",1)
                alarm,call,tag,_=choices[stage]
                for i in pos:
                    v=events[off];off+=1
                    assert (v["product"],v["id"],v["index"],v["arm"],v["phase"])==(p,ids[i],i,k,phase)
                    assert v["ms"]>0 and v["cpu_ms"]>0 and np.isfinite(v["ms"])
                    assert v["flag"]==alarm[0,i+16] and v["called"]==call[0,i+16]
                    ident=stage if stage in FIXED else tag+(".positive" if v["called"] else ".need")
                    assert actual(v)==desired(ident+"."+method,i+16,ref,loc)
                    # Verify the common trace after independently checking the requested head.
                    base=ident+".alert"
                    u=dict(v,arm=base,center=expected(ref,base,i+16)[-1])
                    counts=verify(u,i+16,ref,pre,meta["setup"])
                    pred={q:value for q,value in v.items() if q not in ("peak_mib","above_mib","reserved_mib","ms","cpu_ms","phase")}
                    assert pred==seen.setdefault((i,k),pred)
                    data[k,i].append(dict(**v,**counts))
        measures[p],ratios=evaluate(p,keys,rows,g,loc,choices)
        for i,r in enumerate(dev):
            for k in keys:
                a,b=data[k,i][-2:]
                assert a["phase"]=="forward" and b["phase"]=="reverse"
                assert (a["center"] is not None)==a["flag"]
                item=dict(product=p,id=r["id"],arm=k,alert=int(a["flag"]),called=int(a["called"]),
                    positive=int(r["label"]),tiny=int(r["tiny"]),forward=a["ms"],reverse=b["ms"],
                    cpu_ms=.5*(a["cpu_ms"]+b["cpu_ms"]),extra=max(a["above_mib"],b["above_mib"]),
                    peak=max(a["peak_mib"],b["peak_mib"]),reserved=max(a["reserved_mib"],b["reserved_mib"]),
                    full_queries=a["full_queries"],patches=a["patches"],dots=a["dots"],neighbor_queries=a["extra"],
                    reported=int(a["flag"]),side=a["side"],first=a["ix"][0],second=a["ix"][1])
                if a["flag"]:
                    u,v=a["center"]
                    n=SUB*(a["side"]//14)
                    assert 0<=min(u,v)<max(u,v)<n*n
                    item.update(c1=u,c2=v)
                    if r["tiny"]:
                        for size,fraction in zip(BUDGET,ratios[k][i],strict=True):
                            item["cover"+str(size)]=fraction
                logs.append(item)
        print(p,off,flush=True)
    assert off==len(events) and len(logs)==506*len(keys)
    return info,uuid,nobs,items,logs,hardware,measures


def brief(records,p):
    u=summarize(records,p,BUDGET)
    u["reported"]=sum(v["reported"] for v in records)
    u["neighbor_queries"]=np.mean([v["neighbor_queries"] for v in records])
    u["process_ms"]=np.mean([v["cpu_ms"] for v in records])
    for a in BUDGET:
        assert u.pop("hit"+str(a))==u["joint"+str(a)]
    return u


def main():
    run=parents()[0]
    info,uuid,nobs,items,logs,hardware,measures=score(run)
    keys=info["keys"]
    rows=[brief([a for a in logs if a["arm"]==k],"all") for k in keys]
    by=[brief([a for a in logs if a["arm"]==k and a["product"]==p],p) for p in P for k in keys]
    for r in by:
        r.update(measures[r["product"]][r["arm"]])
    with parent_file(info["source"],"macro.csv").open() as f:
        expected_rows={a["arm"]:a for a in csv.DictReader(f)}
    for r in rows:
        pick=[v for v in by if v["arm"]==r["arm"]]
        for k in measures[P[0]][r["arm"]]:
            r[k]=np.mean([v[k] for v in pick])
        stage,model=r["arm"].rsplit(".",1)
        tag,mode=(stage,"fixed") if stage in FIXED else stage.split(".")
        for b in BUDGET:
            r["macro_capture"+str(b)]=np.mean([v["capture"+str(b)] for v in pick])
            name=f"{tag}.{mode}.{model}.{model}.{b}"
            if name in expected_rows:
                old=expected_rows[name]
                for k in ("fp","calls","joint","half"):
                    now=k+str(b) if k in ("joint","half") else k
                    assert r[now]==int(old[k])
                for k in ("m14_cover","m14_hit","m14_half"):
                    assert np.isclose(r[k+str(b)],float(old[k]))
    if "selector" in info:
        with parent_file(info["selector"],"macro.csv").open() as f:
            wide={a["arm"]:a for a in csv.DictReader(f)}
        for r in rows:
            stage,model=r["arm"].rsplit(".",1)
            if stage not in ("shape50.wide","shape50.wider") or model in ("MG","plainMG"):
                continue
            for b in BUDGET:
                key=f"{model}.{b}.far__"+("100.0" if stage=="shape50.wide" else "200.0")
                old=wide[key]
                for k in ("calls","half","joint","m14_cover","m14_joint","m14_half"):
                    now=k.replace("m14_joint","m14_hit")+("" if k=="calls" else str(b))
                    assert np.isclose(r[now],float(old[k]))
    refs=[k for k in keys if k.startswith(("shape50.need.","shape50.positive.","shape50.wide."))]
    comparison,scenarios=paired(logs,items,keys,refs)
    for name,data in (("all",logs),("macro",rows),("by",by),("paired",comparison),("scenario",scenarios),("setup",hardware)):
        table(name+".csv",data)
    node="DINO26d2" if "selector" in info else "DINO26b6"
    dump_metrics([metric(node,"six-dev",r["arm"],"mean_ms",r["mean_ms"],"ms","macro.csv") for r in rows])
    save("summary.json",dict(source=run,uuid=uuid,samples=nobs,batch=1,events=info["events"],requests=len(logs),
        arms=len(keys),preheated=10,areas=BUDGET,boundary=info["boundary"],
        capture="Pooled over 213 tiny. Macro capture and m14 equal weight over six products. Negative returns no center.",
        note="Time includes center prediction, excludes downstream pixel-set materialization and review."))


if __name__=="__main__":
    main()
