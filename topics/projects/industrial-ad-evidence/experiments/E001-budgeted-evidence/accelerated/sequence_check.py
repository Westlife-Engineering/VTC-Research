"""T4l. Independently rejoin U22, M06, T4m and the actual staged requests by item."""
from collections import defaultdict
import numpy as np
from common import expired,parent_file,read_jsonl,save
from scorecard import parents,read,table
from timing import stat
from accelerated.binary import SEED,key
from accelerated.mixture import quantile,weights
from accelerated.sequence import ARMS,CONTROL,FOCUS
from accelerated.sequence_plan import oracle
from accelerated.verify import PRODUCT_ORDER,exclusive

RATES=(None,0.,.01,.05,.5,1.)


def collect(run,u22,m06,extra):
    s=read(run)
    assert s["u22"]==u22 and s["warm"]==10 and s["seed"]==SEED and s["workers"]==4
    assert s["schedule"]==list(ARMS) and s["products"]==list(PRODUCT_ORDER)
    uid,n=exclusive(run)
    logs=read_jsonl(parent_file(run,"latency.jsonl"))
    offset=0
    rows=[]; checks=[]; setup=[]
    for p in PRODUCT_ORDER:
        audit=oracle(p,u22,m06,extra)
        m=read(run,p+".json")
        dev=audit["rows"]
        rows.extend(dev)
        assert m["ref"]==audit["ref"] and m["train"]==audit["train"] and m["ids"]==[r["id"] for r in dev]
        assert len(set(m["ref"]+m["train"]+m["ids"]))==24+len(dev)
        assert m["fit"]["cut"]==audit["cut"] and m["fit"]["z"]==audit["fit"] and m["forced"]==audit["forced"]
        assert m["fit"]["raw"][key(14)]==audit["raw14"][:16]
        setup.append(dict(product=p,**m["setup"]))
        start=offset
        raw14=0
        first={}
        for phase in ("warm","forward","reverse"):
            order=list(range(len(dev)))
            if phase=="warm":
                order=order[:10]
            labels=list(ARMS)
            if phase=="reverse":
                labels.reverse()
                order.reverse()
            for k in labels:
                spec=ARMS[k]
                for j in order:
                    row=logs[offset]
                    offset+=1
                    expected=audit["targets"][k][j]
                    assert (row["phase"],row["product"],row["id"],row["label"],row["index"])==(phase,p,dev[j]["id"],k,j)
                    assert (row["alert"],row["depth"],tuple(row["z"]))==expected[:3]
                    assert row["threshold"]==audit["cut"][k]
                    assert 0<row["ms"]<1800*1000 and row["cpu_ms"]>0
                    assert 0<row["peak_mib"]<=row["reserved_mib"]<12288
                    taps=spec.levels[:len(row["raw"])]
                    assert taps[-1]==row["depth"]
                    for d,z,x in zip(taps,row["z"],row["raw"],strict=True):
                        assert first.setdefault((j,d),x)==x
                        mu,sd=m["fit"]["norm"][key(d)]
                        assert (x-mu)/sd==z
                        if d==14:
                            assert x==audit["raw14"][16+j]
                            raw14+=1
        assert raw14==2*(10+2*len(dev))
        checks.append(dict(product=p,n=len(dev),calls=offset-start,uuid=uid,observations=n,
                           raw=sum(len(v["z"]) for v in logs[start:offset]),layer14=raw14,layer14_trainfit=16))
    assert offset==len(logs)==s["total"]==30016
    assert len(rows)==len({r["id"] for r in rows})==506
    table("setup.csv",setup)
    table("checks.csv",checks)
    return rows,logs


def align(rows,logs):
    times={}; cpu={}; depth={}; alert={}; cost={}; reads={}
    for k in ARMS:
        events=[r for r in logs if r["label"]==k]
        lookup={(r["id"],r["phase"]):r for r in events}
        assert len(events)==len(lookup)==1072
        def values(field):
            return np.array([[lookup[r["id"],phase][field] for phase in ("forward","reverse")] for r in rows])
        times[k]=values("ms")
        cpu[k]=values("cpu_ms")
        depth[k]=values("depth")[:,0]
        alert[k]=values("alert")[:,0]
        reads[k]=np.array([len(lookup[r["id"],"forward"]["z"]) for r in rows])
        cost[k]=dict(peak_mib=max(r["peak_mib"] for r in events),reserved_mib=max(r["reserved_mib"] for r in events),
                     warm_ms=sum(r["ms"] for r in events if r["phase"]=="warm"))
    return times,cpu,depth,alert,cost,reads


def references(k,times):
    root=k.split(".")[0]
    pair="full12_20" if root in ("tri12","clip12_100") else "full16_23"
    controls=[root+".all",pair]
    if root in CONTROL:
        controls.append(root+".shuffle")
    controls.extend(arm for arm in ("clip12_100.need","tri12.need","tri.need","four_wide.need") if arm!=k)
    controls.extend(a for a in ARMS if a.startswith("b"))
    return list(dict.fromkeys(controls))


def timing(rows,times,cpu,depth,alert,cost,reads):
    rng=np.random.default_rng(704)
    groups=defaultdict(list)
    for j,r in enumerate(rows):
        groups[r["product"],r["label"],bool(r["tiny"])].append(j)
    ix=np.hstack([rng.choice(g,(4096,len(g))) for g in groups.values()])
    fixed=np.hstack(list(groups.values()))
    boot={}
    w={rate:weights(rows,PRODUCT_ORDER,rate) for rate in RATES}
    for k,x in times.items():
        expired()
        boot[k]=x.mean(1)[ix].mean(1),np.percentile(x[ix],95,axis=(1,2)),(x.mean(1)[ix]*w[.01][fixed]).sum(1)
    products=np.array([r["product"] for r in rows])
    pos=np.array([bool(r["label"]) for r in rows])
    tiny=np.array([bool(r["tiny"]) for r in rows])
    assert pos.sum()==275 and tiny.sum()==213 and not (tiny&~pos).any()
    all_rows=[]; per_product=[]; branches=[]; pairs=[]; traffic=[]
    for k,spec in ARMS.items():
        expired()
        direct=k.split(".")[0]+".all" if spec.guards else k
        diff=alert[k]!=alert[direct]
        if spec.kind!="shuffle":
            assert not diff.any()
        else:
            need=k.replace(".shuffle",".need")
            for p in PRODUCT_ORDER:
                assert sorted(depth[k][products==p])==sorted(depth[need][products==p])
        if spec.kind=="need":
            for base in references(k,times):
                gap=times[k]-times[base]
                lo,hi=np.quantile(boot[k][0]-boot[base][0],[.025,.975])
                lo95,hi95=np.quantile(boot[k][1]-boot[base][1],[.025,.975])
                lo1,hi1=np.quantile(boot[k][2]-boot[base][2],[.025,.975])
                pairs.append(dict(arm=k,base=base,n=len(gap),delta=gap.mean(),lo=lo,hi=hi,forward=gap[:,0].mean(),
                                  reverse=gap[:,1].mean(),p95=np.percentile(times[k],95)-np.percentile(times[base],95),
                                  lo95=lo95,hi95=hi95,disagree=(alert[k]!=alert[base]).sum(),faster=(gap.mean(1)<0).sum(),
                                  one_pct=w[.01]@gap.mean(1),lo_one=lo1,hi_one=hi1,
                                  p95_one=quantile(times[k],w[.01])-quantile(times[base],w[.01])))
        if spec.kind in ("need","shuffle"):
            for d in spec.levels:
                group=depth[k]==d
                wall=times[k][group]
                assert group.any()
                base={20:"full12_20",23:"full16_23"}.get(d,"b"+str(d))
                branches.append(dict(arm=k,exit=d,objects=group.sum(),normal=(group&~pos).sum(),**stat(wall.ravel()),
                                     base=base,vs_same_depth=(wall-times[base][group]).mean(),
                                     vs_all=(wall-times[direct][group]).mean()))
        for p in ("all",*PRODUCT_ORDER):
            mask=products==p if p!="all" else np.ones(len(rows),bool)
            timing=times[k][mask]
            record=dict(product=p,arm=k,role=spec.kind,objects=mask.sum(),late=(depth[k][mask]==spec.levels[-1]).sum(),
                        blocks=depth[k][mask].sum(),reads=reads[k][mask].sum(),tp=(alert[k]&mask&pos).sum(),
                        fp=(alert[k]&mask&~pos).sum(),tiny=(alert[k]&mask&tiny).sum(),changed_bounded=diff[mask].sum(),
                        **stat(timing.ravel()),cpu_ms=cpu[k][mask].mean(),forward=timing[:,0].mean(),reverse=timing[:,1].mean())
            if p=="all":
                all_rows.append(dict(**record,**cost[k]))
            else:
                per_product.append(record)
        if spec.kind=="shuffle":
            continue
        for rate,wt in w.items():
            traffic.append(dict(arm=k,rate="observed" if rate is None else rate,late=wt@(depth[k]==spec.levels[-1]),
                                depth=wt@depth[k],reads=wt@reads[k],mean_ms=wt@times[k].mean(1),p95_ms=quantile(times[k],wt),
                                cpu_ms=wt@cpu[k].mean(1),forward=wt@times[k][:,0],reverse=wt@times[k][:,1]))
    table("all.csv",all_rows)
    table("products.csv",per_product)
    table("paired.csv",pairs)
    table("stops.csv",branches)
    table("traffic.csv",traffic)


if __name__=="__main__":
    run,u22,m06,extra,*prior=parents()
    rows,logs=collect(run,u22,m06,extra)
    aligned=align(rows,logs)
    timing(rows,*aligned)
    save("summary.json",dict(run=run,u22=u22,m06=m06,extra=extra,n=len(rows),calls=len(logs),arms=len(ARMS),
                             raw=sum(len(r["z"]) for r in logs),seed=SEED,focus=FOCUS))
