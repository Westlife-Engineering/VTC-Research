"""T4j. Rebuild every decision, distinguish forced controls, and pair by observed item."""
from collections import defaultdict
import numpy as np

from common import expired,parent_file,product_rows,read_jsonl,save
from scorecard import parents,read,table
from timing import stat
from accelerated.binary import ARMS,SEED,random_mask
from accelerated.binary_plan import oracle
from accelerated.verify import PRODUCT_ORDER,exclusive


def collect(run,u21,m06):
    s=read(run)
    assert s["u21"]==u21 and s["warm"]==10 and s["seed"]==SEED and s["workers"]==4
    assert s["schedule"]==list(ARMS)
    uid,n=exclusive(run)
    logs=read_jsonl(parent_file(run,"latency.jsonl"))
    offset=0
    rows=[]; checks=[]; setup=[]
    for p in PRODUCT_ORDER:
        audit=oracle(p,u21,m06)
        m=read(run,p+".json")
        dev=audit["rows"]
        rows.extend(dev)
        assert m["ref"]==[r["id"] for r in product_rows(p,"extra",roles=("extra",))["extra"]]
        assert m["train"]==audit["train"] and m["ids"]==[r["id"] for r in dev]
        assert len(set(m["ref"]+m["train"]+m["ids"]))==24+len(dev)
        assert m["fit"]["cut"]==audit["cut"] and m["fit"]["z"]==audit["fit"] and m["masks"]==audit["masks"]
        setup.append(dict(product=p,**m["setup"]))
        start=offset
        for phase in ("warm","forward","reverse"):
            order=list(range(len(dev)))
            if phase=="warm":
                order=order[:10]
            labels=list(ARMS)
            if phase=="reverse":
                labels.reverse(); order.reverse()
            for k in labels:
                spec=ARMS[k]
                for j in order:
                    row=logs[offset]
                    offset+=1
                    expected=audit["targets"][k][j]
                    assert (row["phase"],row["product"],row["id"],row["label"],row["index"])==(phase,p,dev[j]["id"],k,j)
                    assert (row["alert"],row["second"],tuple(row["z"]))==expected[:3]
                    assert row["threshold"]==audit["cut"][k]
                    assert 0<row["ms"]<1800*1000 and row["cpu_ms"]>0
                    assert 0<row["peak_mib"]<=row["reserved_mib"]<12288
                    if spec.r:
                        x=row["z"][0]
                        assert (row["lower"],row["upper"])==(x-spec.r,x+spec.r)
                        if spec.kind=="need":
                            t=row["threshold"]
                            assert row["second"]==(row["lower"]<=t<row["upper"])
        checks.append(dict(product=p,n=len(dev),calls=offset-start,uuid=uid,observations=n,raw=sum(len(v["z"]) for v in logs[start:offset])))
    assert offset==len(logs)==s["total"]==23584
    assert len(rows)==len({r["id"] for r in rows})==506
    table("setup.csv",setup)
    table("checks.csv",checks)
    return rows,logs


def align(rows,logs):
    times={}; cpu={}; called={}; alert={}; cost={}
    for k in ARMS:
        events=[r for r in logs if r["label"]==k]
        lookup={(r["id"],r["phase"]):r for r in events}
        assert len(lookup)==len(events)==1072
        def values(field):
            return np.array([[lookup[r["id"],phase][field] for phase in ("forward","reverse")] for r in rows])
        times[k]=values("ms")
        cpu[k]=values("cpu_ms")
        called[k]=values("second")[:,0]
        alert[k]=values("alert")[:,0]
        cost[k]=dict(peak_mib=max(r["peak_mib"] for r in events),reserved_mib=max(r["reserved_mib"] for r in events),
                     warm_ms=sum(r["ms"] for r in events if r["phase"]=="warm"),
                     reads=sum(len(r["z"]) for r in events if r["phase"]=="forward"))
    return times,cpu,called,alert,cost


def timing(rows,times,cpu,called,alert,cost):
    rng=np.random.default_rng(704)
    groups=defaultdict(list)
    for j,r in enumerate(rows):
        groups[r["product"],r["label"],bool(r["tiny"])].append(j)
    ix=np.hstack([rng.choice(g,(4096,len(g))) for g in groups.values()])
    boot={}
    for k,x in times.items():
        expired()
        boot[k]=x.mean(1)[ix].mean(1),np.percentile(x[ix],95,axis=(1,2))
    products=np.array([r["product"] for r in rows])
    pos=np.array([bool(r["label"]) for r in rows])
    tiny=np.array([bool(r["tiny"]) for r in rows])
    assert pos.sum()==275 and tiny.sum()==213 and not (tiny&~pos).any()
    all_rows=[]; per_product=[]; branches=[]; pairs=[]
    for k,spec in ARMS.items():
        direct=".".join(k.split(".")[:2])+".all" if spec.r else k
        diff=alert[k]!=alert[direct]
        if spec.kind!="shuffle":
            assert not diff.any()
        if spec.kind=="need":
            twin=k.replace(".need",".shuffle")
            for p in PRODUCT_ORDER:
                assert called[k][products==p].sum()==called[twin][products==p].sum()
            first="b"+str(spec.levels[0])
            raw="b"+"_".join(map(str,spec.levels))
            band="band"+raw[1:]
            for base in dict.fromkeys([direct,twin,first,raw,band,"b12","b16","b18","b12_16","b16_18","b12_16_18"]):
                gap=times[k]-times[base]
                lo,hi=np.quantile(boot[k][0]-boot[base][0],[.025,.975])
                lo95,hi95=np.quantile(boot[k][1]-boot[base][1],[.025,.975])
                pairs.append(dict(arm=k,base=base,n=len(gap),delta=gap.mean(),lo=lo,hi=hi,forward=gap[:,0].mean(),
                                  reverse=gap[:,1].mean(),p95=np.percentile(times[k],95)-np.percentile(times[base],95),
                                  lo95=lo95,hi95=hi95,disagree=(alert[k]!=alert[base]).sum(),faster=(gap.mean(1)<0).sum()))
            for event in (False,True):
                group=called[k]==event
                wall=times[k][group]
                branches.append(dict(arm=k,second=event,objects=group.sum(),**stat(wall.ravel().tolist()),
                                     vs_first=(wall-times[first][group]).mean(),vs_full=(wall-times[direct][group]).mean()))
        for p in ("all",*PRODUCT_ORDER):
            mask=products==p if p!="all" else np.ones(len(rows),bool)
            timing=times[k][mask]
            record=dict(product=p,arm=k,role=spec.kind,objects=mask.sum(),second=called[k][mask].sum(),
                        second_neg=(called[k]&mask&~pos).sum(),tp=(alert[k]&mask&pos).sum(),fp=(alert[k]&mask&~pos).sum(),
                        tiny=(alert[k]&mask&tiny).sum(),changed_bounded=diff[mask].sum(),
                        **stat(timing.ravel().tolist()),cpu_ms=cpu[k][mask].mean(),
                        forward=timing[:,0].mean(),reverse=timing[:,1].mean())
            if p=="all":
                all_rows.append(dict(**record,**cost[k]))
            else:
                per_product.append(record)
    table("all.csv",all_rows)
    table("products.csv",per_product)
    table("paired.csv",pairs)
    table("branches.csv",branches)


def sensitivity(rows,logs,called,alert):
    """Shuffle existing actions; additional seeds affect scoring only."""
    observed={(r["label"],r["id"]):r for r in logs if r["phase"]=="forward"}
    pos=np.array([bool(r["label"]) for r in rows])
    tiny=np.array([bool(r["tiny"]) for r in rows])
    pieces=[np.flatnonzero([r["product"]==p for r in rows]) for p in PRODUCT_ORDER]
    assert np.array_equal(np.concatenate(pieces),np.arange(506))
    summary=[]; results=[]
    for name,spec in ARMS.items():
        if spec.kind!="need":
            continue
        expired()
        full=alert[name]
        shuffled=name.replace(".need",".shuffle")
        records=[observed[name,r["id"]] for r in rows]
        first=np.array([r["z"][0]>r["threshold"] for r in records])
        counts=[int(called[name][piece].sum()) for piece in pieces]
        flip=first!=full
        assert not (flip&~called[name]).any()
        values=[]
        for seed in range(SEED,SEED+4097):
            picked=np.concatenate([random_mask(p,len(piece),n,seed)
                                   for p,piece,n in zip(PRODUCT_ORDER,pieces,counts,strict=True)])
            pred=np.where(picked,full,first)
            if seed==SEED:
                assert np.array_equal(pred,alert[shuffled]) and np.array_equal(picked,called[shuffled])
                continue
            rec=dict(tp=(pred&pos).sum(),fp=(pred&~pos).sum(),tiny=(pred&tiny).sum(),
                     disagreement=(pred!=full).sum(),changes=(pred!=first).sum(),overlap=(picked&called[name]).sum())
            values.append(rec)
            results.append(dict(arm=name,seed=seed,**rec))
        for k in values[0]:
            x=np.array([r[k] for r in values])
            lo,med,hi=np.percentile(x,[2.5,50.,97.5])
            row=dict(arm=name,metric=k,calls=called[name].sum(),useful=flip.sum(),
                     early_tp=(first&pos).sum(),early_tiny=(first&tiny).sum(),early_fp=(first&~pos).sum(),
                     n=len(x),mean=x.mean(),lo=lo,median=med,hi=hi,minimum=x.min(),maximum=x.max())
            summary.append(row)
    table("shuffle.csv",summary)
    table("seeds.csv",results)


if __name__=="__main__":
    run,u21,m06,*prior=parents()
    rows,logs=collect(run,u21,m06)
    aligned=align(rows,logs)
    timing(rows,*aligned)
    sensitivity(rows,logs,aligned[2],aligned[3])
    save("summary.json",dict(run=run,u21=u21,m06=m06,n=len(rows),calls=len(logs),arms=len(ARMS),
                             raw=sum(len(r["z"]) for r in logs),timed_seed=SEED,replayed_seeds=4096))
