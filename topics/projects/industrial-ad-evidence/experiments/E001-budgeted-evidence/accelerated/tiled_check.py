"""T4q. Validate two banks on every request, downstream quality and paired service times."""
from collections import defaultdict
import numpy as np
from common import expired,parent_file,read_jsonl,save
from scorecard import parents,read,table
from timing import stat
from accelerated.binary import key
from accelerated.mixture import weights,quantile
from accelerated.sequence import ARMS
from accelerated.tiled import DEPTHS,POLICIES,MATCH,MODES,schedule
from accelerated.verify import PRODUCT_ORDER,dev,exclusive


def verify(run,verified):
    m=read(run)
    assert m["total"]==23584 and m["arms"]==list(POLICIES)
    uid,n=exclusive(run)
    auth=read(verified)
    old=auth["run"]
    assert auth["calls"]==30016
    reference={}
    layers={}
    for ev in read_jsonl(parent_file(old,"latency.jsonl")):
        if ev["phase"]!="forward":
            continue
        label=ev["label"]
        id_=ev["id"]
        for d,x,z in zip(ARMS[label].levels[:len(ev["raw"])],ev["raw"],ev["z"],strict=True):
            assert layers.setdefault((id_,d),(x,z))==(x,z)
        if label in MATCH:
            reference[label,id_]=(ev["alert"],ev["depth"],ev["z"],ev["raw"],ev["threshold"])
    logs=read_jsonl(parent_file(run,"latency.jsonl"))
    offset=0
    rows=[]; checks=[]; setup=[]
    for p in PRODUCT_ORDER:
        block=read(old,p+".json")
        report=read(run,p+".json")
        records=dev(p)
        assert report["ids"]==block["ids"]==[r["id"] for r in records]
        assert report["ref"]==block["ref"] and report["train"]==block["train"]
        for d in DEPTHS:
            for field in ("raw","z","norm"):
                assert report["fit"][field][key(d)]==block["fit"][field][key(d)]
        for label,s in POLICIES.items():
            t=report["fit"]["cut"][label]
            if label in MATCH:
                assert t==block["fit"]["cut"][label]
            else:
                vals=[np.array(block["fit"]["z"][key(d)]) for d in s.levels]
                assert t==np.mean(np.stack(vals),axis=0).max()
                for r in records:
                    pairs=[layers[r["id"],d] for d in s.levels]
                    raw,z=map(list,zip(*pairs,strict=True))
                    v=np.mean(z)
                    reference[label,r["id"]]=(bool(v>t),s.levels[-1],z,raw,t)
        size={mode:list(report["fit"]["bank_bytes"][mode].values()) for mode in MODES}
        assert all(len(set(v))==1 and len(v)==len(DEPTHS) for v in size.values())
        setup.append(dict(product=p,block_mib=size["block"][0]/2**20,tile_mib=size["tile"][0]/2**20,**report["setup"]))
        start=offset
        rows.extend(records)
        plan=schedule(p)
        assert [tuple(a) for a in report["plan"]]==plan
        for phase in ("warm","forward","reverse"):
            order=list(range(len(records)))
            if phase=="warm":
                order=order[:10]
            if phase=="reverse":
                order.reverse()
                plan.reverse()
            for label,method in plan:
                for j in order:
                    ev=logs[offset]
                    offset+=1
                    id_=records[j]["id"]
                    assert (ev["phase"],ev["id"],ev["index"],ev["product"],ev["label"],ev["mode"])==(phase,id_,j,p,label,method)
                    assert (ev["alert"],ev["depth"],ev["z"],ev["raw"],ev["threshold"])==reference[label,id_]
                    assert 0<ev["ms"]<1.8e6 and ev["cpu_ms"]>0 and 0<ev["peak_mib"]<=ev["reserved_mib"]<12288
        part=logs[start:offset]
        checks.append(dict(product=p,uuid=uid,samples=n,n=len(records),calls=len(part),raw=sum(len(e["raw"]) for e in part),
                           shared=sum(e["label"] in MATCH for e in part),fit=len(DEPTHS)*16))
    assert offset==m["total"]==len(logs)
    assert len(rows)==len(set(r["id"] for r in rows))==506
    table("setup.csv",setup)
    table("checks.csv",checks)
    return rows,logs


def analyze(rows,logs):
    y=np.array([bool(r["label"]) for r in rows])
    tiny=np.array([bool(r["tiny"]) for r in rows])
    products=np.array([r["product"] for r in rows])
    assert y.sum()==275 and tiny.sum()==213
    w=weights(rows,PRODUCT_ORDER,.01)
    groups=defaultdict(list)
    for j,r in enumerate(rows):
        groups[r["product"],r["label"],bool(r["tiny"])].append(j)
    gen=np.random.default_rng(704)
    ix=np.hstack([gen.choice(g,(4096,len(g))) for g in groups.values()])
    events=defaultdict(dict)
    for ev in logs:
        d=events[ev["label"],ev["mode"]]
        ix_=ev["id"],ev["phase"]
        assert ix_ not in d
        d[ix_]=ev
    timings={}; lengths={}; results={}; boot={}
    totals=[]; breakdown=[]; pairs=[]; by_read=[]
    for (name,mode),items in events.items():
        expired()
        assert len(items)==1072
        def get(f):
            return np.array([[items[r["id"],q][f] for q in ("forward","reverse")] for r in rows])
        k=name,mode
        x=timings[k]=get("ms")
        cpu=get("cpu_ms")
        depth=get("depth")[:,0]
        alert=results[k]=get("alert")[:,0]
        reads=lengths[k]=np.array([len(items[r["id"],"forward"]["raw"]) for r in rows])
        boot[k]=x.mean(1)[ix].mean(1),np.percentile(x[ix],95,axis=(1,2))
        for p in ("all",*PRODUCT_ORDER):
            sub=(products==p) if p!="all" else np.ones(len(rows),bool)
            v=x[sub]
            row=dict(product=p,arm=name,mode=mode,objects=sub.sum(),reads=reads[sub].sum(),blocks=depth[sub].sum(),
                     tp=(alert&y&sub).sum(),fp=(alert&~y&sub).sum(),tiny=(alert&tiny&sub).sum(),**stat(v.ravel()),
                     forward=v[:,0].mean(),reverse=v[:,1].mean(),cpu_ms=cpu[sub].mean())
            if p=="all":
                totals.append(dict(**row,peak_mib=max(a["peak_mib"] for a in items.values()),
                                   reserved_mib=max(a["reserved_mib"] for a in items.values()),
                                   warm_ms=sum(a["ms"] for a in items.values() if a["phase"]=="warm"),
                                   one_pct=w@x.mean(1),p95_one=quantile(x,w)))
            else:
                breakdown.append(row)
    for name,arm in POLICIES.items():
        k=name,"tile"
        block=name,"block"
        assert np.array_equal(lengths[k],lengths[block]) and np.array_equal(results[k],results[block])
        delta=timings[k]-timings[block]
        for reads in sorted(set(lengths[k])):
            subset=lengths[k]==reads
            by_read.append(dict(arm=name,reads=reads,n=subset.sum(),mean_delta=delta[subset].mean(),
                                per_read_delta=delta[subset].mean()/reads,forward=delta[subset,0].mean(),
                                reverse=delta[subset,1].mean()))
        compare=[block]
        if arm.kind=="need":
            compare.extend((label,"tile") for label in POLICIES if label!=name)
        for base in compare:
            gap=timings[k]-timings[base]
            lo,hi=np.quantile(boot[k][0]-boot[base][0],[.025,.975])
            lo95,hi95=np.quantile(boot[k][1]-boot[base][1],[.025,.975])
            pairs.append(dict(arm=name,mode="tile",base=base[0],base_mode=base[1],delta=gap.mean(),lo=lo,hi=hi,
                              forward=gap[:,0].mean(),reverse=gap[:,1].mean(),
                              p95=np.percentile(timings[k],95)-np.percentile(timings[base],95),lo95=lo95,hi95=hi95,
                              faster=(gap.mean(1)<0).sum(),disagree=(results[k]!=results[base]).sum(),
                              one_pct=w@gap.mean(1),p95_one=quantile(timings[k],w)-quantile(timings[base],w)))
    table("all.csv",totals)
    table("products.csv",breakdown)
    table("paired.csv",pairs)
    table("reads.csv",by_read)


if __name__=="__main__":
    run,verified,*prior=parents()
    rows,logs=verify(run,verified)
    analyze(rows,logs)
    save("summary.json",dict(source=run,verified=verified,calls=len(logs),n=len(rows),raw=sum(len(r["raw"]) for r in logs),
                             arms=len(POLICIES)*2,preexisting=len(MATCH)*2))
