"""Audit T4c and subsequent paired timing against each M05 call and M04 fit-only policy."""
import argparse
import csv
from collections import defaultdict
import numpy as np
from common import expired,parent_file,product_rows,read_jsonl,save,sha,PRODUCTS,EXPAND
from contrast.time_score import routes
from scorecard import parents,read,table
from timing import stat

PRODUCT_ORDER=PRODUCTS+EXPAND


def dev(p):
    rows=product_rows(p,"manifest" if p in PRODUCTS else "extension",roles=("dev",))["dev"]
    return sorted(rows,key=lambda q:sha(("M05/856/"+q["id"]).encode()))


def ordinary(slot):
    a,b,mode=slot
    return a if b is None else a+"+"+b+"/"+mode


def prior(run):
    root=read(run)["source"]
    records={}
    for entry in read_jsonl(parent_file(root,"latency.jsonl")):
        key=(entry["product"],entry["id"],entry["arm"],entry["stage"])
        assert key not in records
        records[key]=entry
    assert len(records)==16080
    with parent_file(run,"all.csv").open() as f:
        quality={r["arm"]:r for r in csv.DictReader(f)}
    assert len(quality)==15
    return root,records,quality


def exclusive(run):
    cfg=read(run,"config.json")
    uuid=cfg["hardware"]["uuid"]
    assert uuid==cfg["env"]["CUDA_VISIBLE_DEVICES"] and "," not in uuid
    occupancy=read(run,"occupancy.json")["samples"]
    assert occupancy and all(not x["foreign"] and x["state"].split(",")[0]==uuid for x in occupancy)
    return uuid,len(occupancy)


def summary(items):
    values=[x["ms"] for x in items]
    result=dict(**stat(values),peak_mib=max(x["peak_mib"] for x in items),
                reserved_mib=max(x["reserved_mib"] for x in items),second=sum(x["called"] for x in items),
                err=max(x["error"] for x in items))
    if all("cpu_ms" in x for x in items):
        result["process_ms"]=float(np.mean([x["cpu_ms"] for x in items]))
    return result


def verify(run,root,ref,fusion=None):
    from accelerated.fusion import LABEL,ROUTES,FUSED,schedule
    cfg=read(run,"protocol.json")
    m=read(run)
    assert cfg["root"]==root and cfg["products"]==m["products"] and cfg["batch"]==1 and cfg["warm"]==10
    uuid,nobs=exclusive(run)
    logs=read_jsonl(parent_file(run,"latency.jsonl"))
    phases=("warm","forward","reverse")
    if fusion:
        assert cfg["m06"]==fusion and [tuple(a) for a in cfg["schedule"]]==schedule() and cfg["labels"]==LABEL
        arms=schedule()
    else:
        slots=cfg["slots"]
        graph=cfg.get("graph_keys",[ordinary(s) for s in slots])
        arms=[(ordinary(s),k) for s in slots for k in cfg["methods"] if k!="graph" or ordinary(s) in graph]
    assert len(arms)==len(set(arms))
    checks=[]
    setup=[]
    devs=[]
    offset=0
    for p in cfg["products"]:
        rows=dev(p)
        if cfg["probe"]:
            rows=rows[:10]
        devs.extend(rows)
        params=read(run,p+".json")
        assert params["ids"]==[q["id"] for q in rows]
        offline=params["setup"]
        z=read(root,p+".json")
        ix={key:i for i,key in enumerate(z["ids"])}
        if fusion:
            new=read(fusion,p+".json")
            assert z["ids"]==new["ids"]
            from accelerated.fusion import CROSS
            slots=[(*ROUTES[CROSS],"band")]
            targets={k:(v,b,max(v[:16])) for k,v,b,_ in routes(slots,z)}
            for k,lbl in LABEL.items():
                if k==CROSS:
                    continue
                values=new["scores"][lbl]
                called=np.zeros(len(values),bool)
                called[new["calls"][lbl]]=True
                targets[k]=values,called,max(values[:16])
        else:
            targets={k:(v,b,max(v[:16])) for k,v,b,_ in routes(slots,z)}
        assert all(offline["cut"][k]==c for k,(_,_,c) in targets.items())
        size=sum(b["bytes"] for b in offline["banks"].values())/2**20
        stage=dict(run=run,product=p,uuid=uuid,bank_mib=size,graphs=len(offline.get("steps",[])))
        if fusion:
            stage["graphs"]=0
            stage["workers_s"]=m["threads"]["seconds"]
        for tag,item in (("load",m["load"]),("layout",m["static"]),("bank",offline["paths"]),("capture",offline.get("capture",{}))):
            stage.update({tag+"_"+k:v for k,v in item.items()})
        setup.append(stage)
        begin=offset
        overlap=0
        seen={}
        for phase in phases:
            order=rows[:10] if phase=="warm" else rows if phase=="forward" else rows[::-1]
            for arm,kind in arms[::-1] if phase=="reverse" else arms:
                v,calls,cut=targets[arm]
                for row in order:
                    record=logs[offset]
                    offset+=1
                    j=row["id"]
                    assert (record["id"],record["arm"],record["phase"],record["mode"],record["product"])==(j,arm,phase,kind,p)
                    if fusion:
                        assert record["reads"]==(len(FUSED[arm]) if arm in FUSED else 1+int(calls[ix[j]]))
                        assert record["cpu_ms"]>0 and record["label"]==LABEL[arm]
                    assert record["called"]==calls[ix[j]]
                    assert record["alert"]==(v[ix[j]]>cut)==(record["score"]>cut)
                    assert seen.setdefault((arm,j),record["score"])==record["score"]
                    if (p,j,arm,phase) in ref:
                        archived=ref[p,j,arm,phase]
                        assert archived["score"]==record["score"]
                        assert archived["second"]==(record["reads"]>1 if fusion else record["called"])
                        assert archived["alert"]==record["alert"]
                        overlap+=1
                    else:
                        assert fusion and arm in FUSED
                    assert 0<record["ms"]<1800*1000 and 0<record["peak_mib"]<=record["reserved_mib"]<12*1024
                    assert abs(record["score"]-v[ix[j]])==record["error"]<1.e-11
        d=logs[begin:offset]
        checks.append(dict(run=run,product=p,uuid=uuid,observations=nobs,n=len(rows),arms=len(arms),calls=len(d),
                           equal_m05=overlap,same_scoring_table=sum(r["error"]==0 for r in d),max_abs=max(r["error"] for r in d)))
    assert len(logs)==offset
    data=defaultdict(list)
    for record in logs:
        data[record["mode"],record["arm"],record["phase"]=="warm"].append(record)
    assert len(data)==len(m["stats"])==len(arms)*2
    for r in m["stats"]:
        d=data[r["mode"],r["arm"],r["warm"]]
        assert all(summary(d)[k]==v for k,v in r.items() if k not in ("mode","arm","warm"))
    return logs,devs,checks,setup


def intervals(rows,series):
    groups=defaultdict(list)
    for j,r in enumerate(rows):
        groups[r["product"],r["label"],bool(r["tiny"])].append(j)
    rng=np.random.default_rng(704)
    ix=np.hstack([rng.choice(q,(4096,len(q))) for q in groups.values()])
    boot={}
    for key,x in series.items():
        expired()
        boot[key]=x.mean(1)[ix].mean(1),np.percentile(x[ix],95,axis=(1,2))
    def pair(a,b):
        k,ka=a
        name,kind=b
        x,y=series[a],series[b]
        gap=y-x
        lo,hi=np.quantile(boot[b][0]-boot[a][0],[.025,.975])
        l95,h95=np.quantile(boot[b][1]-boot[a][1],[.025,.975])
        return dict(base=k,base_mode=ka,arm=name,mode=kind,n=len(rows),delta=float(gap.mean()),
                    lo=lo,hi=hi,p95=float(np.percentile(y,95)-np.percentile(x,95)),lo95=l95,hi95=h95,
                    faster=int((gap.mean(1)<0).sum()),forward=float(gap[:,0].mean()),reverse=float(gap[:,1].mean()))
    pairs=[]
    for key in series:
        a,m=key
        root=a.split("/")[0]
        first=root.split("+")[0]
        targets=[(a,k) for k in ("m05","cached","graph","parallel","sync") if k!=m]
        if a.endswith("/band"):
            from accelerated.fusion import DUAL,TRIPLE,EARLY
            targets.extend((k,m) for k in [first,root.split("+")[1],root+"/always","7B.392.b18","7B.392.b20",DUAL,TRIPLE,EARLY])
        if a.endswith("/always"):
            targets.append((root.split("+")[1],m))
        for base in dict.fromkeys(targets):
            if base in series:
                pairs.append(pair(base,key))
    return pairs


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--probe",action="store_true")
    ap.add_argument("--fusion",action="store_true")
    args=ap.parse_args()
    root,archive,*runs=parents()
    original,ref,quality=prior(archive)
    fusion=None
    if args.fusion:
        from accelerated.fusion import CROSS,LABEL
        fusion=runs.pop(0)
        assert read(fusion)["source"]==root
        with parent_file(fusion,"macro.csv").open() as f:
            q={r["arm"]:r for r in csv.DictReader(f)}
        for key,lbl in LABEL.items():
            if key==CROSS:
                continue
            row=q[lbl]
            quality[key]=dict(row,alerts=int(row["tp"])+int(row["fp"]))
    checks=[]; setup=[]; rows=[]; logs=[]
    for run in runs:
        if read(run).get("products") is None:
            continue
        group,devs,a,b=verify(run,root,ref,fusion)
        checks.extend(a)
        setup.extend(b)
        rows.extend(devs)
        logs.extend(group)
    assert len(rows)==len(set(r["id"] for r in rows))==(10 if args.probe else 506)
    rows=sorted(rows,key=lambda x:(PRODUCT_ORDER.index(x["product"]),sha(("M05/856/"+x["id"]).encode())))
    table("checks.csv",checks)
    table("setup.csv",setup)
    data=defaultdict(list)
    warm=defaultdict(list)
    by_product=defaultdict(list)
    seen={}
    for item in logs:
        k=item["arm"],item["mode"]
        if item["phase"]=="warm":
            warm[k].append(item)
        else:
            data[k].append(item)
            by_product[k,item["product"]].append(item)
            ix=(k,item["id"],item["phase"])
            assert ix not in seen
            seen[ix]=item
    overall=[]; activation=[]; products=[]; series={}
    for (key,p),events in by_product.items():
        summary_row=dict(arm=key[0],mode=key[1],product=p,**summary(events))
        products.append(summary_row)
    for key,events in data.items():
        a,m=key
        assert len(events)==2*len(rows)
        by_dir={s:[seen[key,r["id"],s] for r in rows] for s in ("forward","reverse")}
        direct=by_dir["forward"]
        reverse=by_dir["reverse"]
        assert all(t["score"]==u["score"] and t["called"]==u["called"] for t,u in zip(direct,reverse,strict=True))
        ms=series[key]=np.stack([[ev["ms"] for ev in by_dir[s]] for s in by_dir],axis=1)
        armed=np.array([t["called"] for t in direct])
        if not args.probe:
            q=quality[a]
            assert int(q["calls"])==int(armed.sum()) and int(q["alerts"])==sum(t["alert"] for t in direct)
            metrics={k:float(q[k]) for k in ("micro","tp","fp","win","macro_tiny","auc_all")}
        else:
            metrics={}
        if fusion:
            metrics["label"]=LABEL[a]
            metrics["readouts"]=sum(t["reads"] for t in direct)
        overall.append(dict(arm=a,mode=m,objects=len(rows),**summary(events),
                            calls=int(armed.sum()),forward=float(ms[:,0].mean()),reverse=float(ms[:,1].mean()),
                            warm_ms=sum(t["ms"] for t in warm[key]),warm_n=len(warm[key]),**metrics))
    for key,ms in series.items():
        a,m=key
        if not a.endswith("/band"):
            continue
        condition=np.array([seen[key,r["id"],"forward"]["called"] for r in rows])
        first,last=a.split("/")[0].split("+")
        for state in [False,True]:
            picked=condition==state
            if not picked.any():
                continue
            for comp in [first,last,a.replace("/band","/always"),"7B.392.b18"]:
                if (comp,m) not in series:
                    continue
                delta=ms[picked]-series[comp,m][picked]
                activation.append(dict(arm=a,mode=m,second=state,n=int(picked.sum()),base=comp,
                                       mean_ms=ms[picked].mean(),p95_ms=np.percentile(ms[picked],95),
                                       delta=delta.mean(),forward=delta[:,0].mean(),reverse=delta[:,1].mean()))
    table("all.csv",overall)
    table("products.csv",products)
    table("branches.csv",activation)
    table("paired.csv",intervals(rows,series))
    save("summary.json",dict(source=original,archive=archive,fusion=fusion,n=len(rows),total=len(logs),arms=len(series),
                             max_abs=max(t["error"] for t in logs),warm=sum(len(v) for v in warm.values()),
                             runs=runs,checks=checks))


if __name__=="__main__":
    main()
