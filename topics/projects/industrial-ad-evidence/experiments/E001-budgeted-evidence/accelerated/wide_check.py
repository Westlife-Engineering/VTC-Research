"""Audit the complete T5b/c measured schedules against U30 and K21 raw grids."""
from collections import defaultdict
import csv
import numpy as np
from common import expired,parent_file,product_rows,read_jsonl,save
from decision.width import SIZES
from earlywin.width import DEPTHS,ARMS as WIDTHS
from scorecard import parents,read,table
from timing import stat
from vision.analyze import reduce
from accelerated.binary import SEED
from accelerated.mixture import quantile,weights
from accelerated.sequence import shuffle
from accelerated.sequence_plan import replay
from accelerated.verify import PRODUCT_ORDER,dev,exclusive
from accelerated.wide_run import design,schedule


def source_label(k):
    if k.startswith("b"):
        return ("full" if "_" in k else "only")+k[1:]
    return k.split(".")[0]


def audit(run,u30,models):
    summary=read(run)
    assert summary["u30"]==u30 and summary["warm"]==10 and summary["workers"]==4
    assert summary["seed"]==SEED and summary["batch"]==1
    assert summary["arms"]=={w:list(s) for w,s in models.items()}
    uid,obs=exclusive(run)
    config=read(run,"config.json")
    source=read(u30)
    logs=read_jsonl(parent_file(run,"latency.jsonl"))
    offset=0
    checks=[]; setup=[]; rows=[]
    for p in summary["products"]:
        expired()
        on=read(run,p+".json")
        archive=read(u30,p+".json")
        stage=source["index"][p]
        cfg=read(stage,"design.json")
        assert cfg["ids"]==archive["ids"] and cfg["refs"]==on["ref"]
        assert tuple(cfg["depths"])==DEPTHS and tuple(cfg["arms"])==WIDTHS
        assert on["train"]==archive["ids"][:16] and on["ref"]==[r["id"] for r in product_rows(p,"extra",roles=("extra",))["extra"]]
        sample=dev(p)
        assert on["ids"]==[r["id"] for r in sample]
        assert len(set(on["ref"]+on["train"]+on["ids"]))==len(sample)+24
        rows.extend(sample)
        ix=[archive["ids"].index(x) for x in on["ids"]]
        assert sorted(ix)==list(range(16,len(sample)+16))
        raw=reduce(np.load(parent_file(stage,"maps.npy"),allow_pickle=False)[list(range(16))+ix],2)
        expected={}
        for w,arms in models.items():
            fit=on["fit"][w]
            actual=raw[:,WIDTHS.index(w)]
            assert fit["raw"]==actual[:16].tolist()
            norms=archive["norm"][w]
            assert {str(j):[fit["mu"][str(j)],fit["sd"][str(j)]] for j in DEPTHS}==norms
            reference=archive["plans"][w]
            for j in DEPTHS:
                assert fit["z"][str(j)]==reference["only"+str(j)]["scores"][:16]
            for k,arm in arms.items():
                plan=reference[source_label(k)]
                assert fit["cut"][k]==plan["cut"]==max(plan["scores"][:16])
                if arm.kind=="shuffle":
                    assert on["forced"][w][k]==shuffle(p,[plan["depth"][j] for j in ix])
                for i,j in enumerate(ix):
                    d=arm.levels[-1]
                    if arm.kind=="need":
                        d=plan["depth"][j]
                        assert plan["reads"][j]==arm.levels.index(d)+1
                    if arm.kind=="shuffle":
                        d=on["forced"][w][k][i]
                    taps=[a for a in arm.levels if a<=d]
                    observed=[reference["only"+str(a)]["scores"][j] for a in taps]
                    values=[actual[i+16,DEPTHS.index(a)] for a in taps]
                    value=replay(arm,observed) if arm.kind=="shuffle" else plan["scores"][j]
                    expected[w,k,i]=(value>plan["cut"],d,observed,values,plan["cut"])
            setup.append(dict(run=run,product=p,uuid=uid,width=w,bank_mib=sum(on["bank_bytes"].values())/2**20,
                              kv_mib=on["kv_bytes"]/2**20,build_s=on["build"]["seconds"],fit_s=on["setup"][w]["seconds"],
                              build_peak_mib=on["build"]["peak_mib"],fit_peak_mib=on["setup"][w]["peak_mib"]))
        order=schedule(p,models)
        assert on["plan"]==[list(x) for x in order]
        start=offset
        for phase in ("warm","forward","reverse"):
            pos=list(range(len(sample)))
            if phase=="warm":
                pos=pos[:10]
            if phase=="reverse":
                pos.reverse()
                order.reverse()
            for w,k in order:
                for j in pos:
                    ev=logs[offset]
                    offset+=1
                    assert (ev["phase"],ev["width"],ev["label"],ev["product"],ev["id"],ev["index"])==(phase,w,k,p,sample[j]["id"],j)
                    assert (ev["alert"],ev["depth"],ev["z"],ev["raw"],ev["threshold"])==expected[w,k,j]
                    assert 0<ev["ms"]<1.8e6 and ev["cpu_ms"]>0 and 0<ev["peak_mib"]<=ev["reserved_mib"]<12288
        events=logs[start:offset]
        checks.append(dict(run=run,product=p,n=len(sample),uuid=uid,device=config["hardware"]["index"],observations=obs,
                           calls=len(events),values=sum(len(e["z"]) for e in events),fit=16*len(models)*len(DEPTHS)))
    assert len(logs)==offset==summary["total"]
    return logs,rows,checks,setup


def compare(k,models):
    w,name=k
    arm=models[w][name]
    pair="b12_20" if arm.levels[-1]==20 else "b23"
    targets=[(w,q) for q in (name.replace(".need",".all"),name.replace(".need",".shuffle"),
                              pair,"b12","b14","b16","b18","b20","b23","tri12.need","clip12_100.need","four_wide.need")]
    for other in models:
        targets.extend((other,q) for q in (name,"b14","b16","b23","tri12.need","four_wide.need"))
    return [t for t in dict.fromkeys(targets) if t!=k and t[1] in models[t[0]]]


def align(rows,logs):
    ev=defaultdict(dict)
    for q in logs:
        series=ev[q["width"],q["label"]]
        ix=q["id"],q["phase"]
        assert ix not in series
        series[ix]=q
    times={};alert={};depth={};cpu={};reads={};cost={}
    for k,g in ev.items():
        assert len(g)==1072
        def get(field):
            return np.array([[g[r["id"],phase][field] for phase in ("forward","reverse")] for r in rows])
        times[k]=get("ms")
        cpu[k]=get("cpu_ms")
        alert[k]=get("alert")[:,0]
        depth[k]=get("depth")[:,0]
        reads[k]=np.array([len(g[r["id"],"forward"]["raw"]) for r in rows])
        cost[k]=dict(peak_mib=max(q["peak_mib"] for q in g.values()),reserved_mib=max(q["reserved_mib"] for q in g.values()),
                     warm_ms=sum(q["ms"] for q in g.values() if q["phase"]=="warm"))
    return times,alert,depth,cpu,reads,cost


def analyze(u30,models,rows,logs):
    with parent_file(u30,"macro.csv").open() as f:
        empirical={(r["policy"],r["arm"]):r for r in csv.DictReader(f)}
    products=np.array([r["product"] for r in rows])
    y=np.array([bool(r["label"]) for r in rows])
    tiny=np.array([bool(r["tiny"]) for r in rows])
    assert y.sum()==275 and tiny.sum()==213
    weight=weights(rows,PRODUCT_ORDER,.01)
    groups=defaultdict(list)
    for j,r in enumerate(rows):
        groups[r["product"],r["label"],bool(r["tiny"])].append(j)
    rng=np.random.default_rng(704)
    ix=np.hstack([rng.choice(g,(4096,len(g))) for g in groups.values()])
    resampling=np.hstack(list(groups.values()))
    times,alert,depth,cpu,reads,cost=align(rows,logs)
    assert len(times)==sum(map(len,models.values()))
    boot={}
    for k,x in times.items():
        expired()
        means=x.mean(1)[ix]
        boot[k]=means.mean(1),np.percentile(x[ix],95,axis=(1,2)),(means*weight[resampling]).sum(1)
    totals=[]; detail=[]; pairs=[]; branches=[]
    for k,x in times.items():
        w,name=k
        spec=models[w][name]
        archive=empirical[w,source_label(name)]
        root=w,name.replace(".shuffle",".need")
        if spec.kind=="shuffle":
            for p in PRODUCT_ORDER:
                assert sorted(depth[k][products==p])==sorted(depth[root][products==p])
        else:
            assert int(archive["tp"])==(alert[k]&y).sum()
            assert int(archive["fp"])==(alert[k]&~y).sum()
            assert int(archive["micro"])==(alert[k]&tiny).sum()
            if spec.kind!="all":
                assert int(archive["blocks"])==depth[k].sum() and int(archive["reads"])==reads[k].sum()
        if spec.kind=="need":
            for base in compare(k,models):
                gap=x-times[base]
                lo,hi=np.percentile(boot[k][0]-boot[base][0],[2.5,97.5])
                l95,h95=np.percentile(boot[k][1]-boot[base][1],[2.5,97.5])
                pair=dict(width=w,arm=name,base_width=base[0],base=base[1],delta=gap.mean(),lo=lo,hi=hi,
                          p95=np.percentile(x,95)-np.percentile(times[base],95),lo95=l95,hi95=h95,
                          forward=gap[:,0].mean(),reverse=gap[:,1].mean(),faster=(gap.mean(1)<0).sum(),
                          disagree=(alert[k]!=alert[base]).sum(),one_pct="",lo_one="",hi_one="",p95_one="")
                if not base[1].endswith(".shuffle"):
                    low,high=np.percentile(boot[k][2]-boot[base][2],[2.5,97.5])
                    pair.update(one_pct=weight@gap.mean(1),lo_one=low,hi_one=high,p95_one=quantile(x,weight)-quantile(times[base],weight))
                pairs.append(pair)
            for d in spec.levels:
                mask=depth[k]==d
                if mask.any():
                    branches.append(dict(width=w,arm=name,stop=d,n_items=mask.sum(),normal=(mask&~y).sum(),
                                         reads=reads[k][mask].sum(),**stat(x[mask].ravel())))
        for p in ("all",*PRODUCT_ORDER):
            group=products==p if p!="all" else np.ones(len(rows),bool)
            subset=x[group]
            item=dict(width=w,arm=name,product=p,role=spec.kind,objects=group.sum(),
                      blocks=depth[k][group].sum(),rows_total=depth[k][group].sum()*SIZES[w],
                      reads=reads[k][group].sum(),end=(depth[k][group]==spec.levels[-1]).sum(),
                      tp=(group&alert[k]&y).sum(),fp=(group&alert[k]&~y).sum(),tiny=(group&alert[k]&tiny).sum(),
                      disagreement=(group&(alert[k]!=alert[root])).sum(),**stat(subset.ravel()),
                      cpu_ms=cpu[k][group].mean(),forward=subset[:,0].mean(),reverse=subset[:,1].mean())
            if p=="all":
                # m14 and ROC05 describe U30's complete score, not the early-return binary output.
                fixed=dict(one_pct="",p95_one="",m14_full="",roc05_full="",auc_full="")
                if spec.kind!="shuffle":
                    fixed.update(one_pct=weight@x.mean(1),p95_one=quantile(x,weight),
                                 m14_full=archive["m14"],roc05_full=archive["roc05"],auc_full=archive["auc"])
                totals.append(dict(**item,**cost[k],**fixed))
            else:
                detail.append(item)
    table("all.csv",totals)
    table("products.csv",detail)
    table("paired.csv",pairs)
    table("stops.csv",branches)


def main():
    u30,a,b,*prior=parents()
    group=read(a)["cohort"]
    assert read(b)["cohort"]==group
    models=design(group)
    logs=[]; rows=[]; checks=[]; setup=[]
    for rid in (a,b):
        events,sample,items,fixture=audit(rid,u30,models)
        logs.extend(events)
        rows.extend(sample)
        checks.extend(items)
        setup.extend(fixture)
    assert len(set(r["id"] for r in rows))==len(rows)==506
    assert len(logs)==1072*sum(map(len,models.values()))
    rows.sort(key=lambda r:PRODUCT_ORDER.index(r["product"]))
    table("checks.csv",checks)
    table("setup.csv",setup)
    analyze(u30,models,rows,logs)
    save("summary.json",dict(u30=u30,runs=[a,b],cohort=group,n=len(rows),calls=len(logs),
                             raw=sum(len(e["raw"]) for e in logs),arms=sum(map(len,models.values()))))


if __name__=="__main__":
    main()
