"""DINO52d. Reconcile single and two-interval measurements, stage costs and ordered pixels."""
import csv
import numpy as np
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl
from contrast.score import P
from evidence.verify import groups
from reexpand.audit import account,complexity,fractions,output
from reexpand.service import verify
from reexpand.split_live import Cost,baseline,plan
from reservoir.audit_live import records,results
from reviewpath.audit import reconstruct
from scorecard import parents,read


def metrics(jobs,keys):
    out={p:{} for p in P}
    for job in jobs:
        with parent_file(job,"by.csv").open() as f:
            for r in csv.DictReader(f):
                k=r["arm"]
                if k not in keys:
                    continue
                assert int(r["fold"])==0
                d={name:float(r[name]) for name in ("m14","m14_half","m14_cover","win","roc05","roc05_half")}
                for a,b in (("T_micro","micro"),("T_fp","fp"),("T_half2048","half2048"),("T_hit2048","joint2048"),
                            ("T_tp","tp"),("T_half512","half512")):
                    d[b]=float(r[a])
                out[r["product"]][k]=d
    assert all(sorted(d)==sorted(keys) for d in out.values())
    return out


def work(v,r):
    if not isinstance(r,Cost):
        return account(v,r)
    x=r.cfg
    # Account for global and local lookup using the original constant-width service.
    plain=x.base
    q=account(dict(v,layer_positions=plain.depth_cost,attention_pairs=plain.attention_cost),plain)
    layers=[3136]*3+[784+3*x.first]*4+[784+3*x.last]*4
    assert sum(layers)==v["layer_positions"] and sum((n+1)**2 for n in layers)==v["attention_pairs"]
    return q


def main():
    run,base,split=parents()[:3]
    uuid,nobs=exclusive(run)
    info=read(run)
    assert [read(base)["job"],*read(split)["source"]]==info["jobs"]
    choices=plan(info["jobs"])
    routes={r.name:r for r in choices}
    keys=list(routes)
    assert keys==info["keys"] and not info["probe"] and info["batch"]==1 and info["warm"]==10
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==1072*len(keys)
    off=0
    logs=[];items=[];hardware=[]
    for p in P:
        expired()
        rows,h,_,refs=groups(p)
        dev=rows[16:]
        ids=[r["id"] for r in rows+h]
        refids=[r["id"] for r in refs]
        dense=baseline(p,choices,ids,refids)
        meta=read(run,p+".json")
        assert meta["train"]==ids[:16] and meta["refs"]==refids and meta["ids"]==ids[16:len(rows)]
        outputs=reconstruct(p,run)
        cache={};seen=set()
        for k in keys:
            np.testing.assert_array_equal(meta["setup"][k],dense[k][0][:16])
        hardware.append(dict(product=p,unique_lists=len(outputs),resident_mib=meta["resident_mib"],
                    fit_ms=1000*meta["fit"]["seconds"],build_ms=1000*meta["build"]["seconds"]))
        def audit(k,v,i):
            verify(v,dense[k],i)
            return work(v,routes[k])
        off,data=records(events,off,dev,keys,p,audit)
        for i,r in enumerate(dev):
            mask=fractions(r)
            for k in keys:
                logs.append(output(p,r,k,data[k,i],mask,outputs,cache,seen))
        assert seen==set(outputs)
        items+=dev
        print(p,off,len(seen),flush=True)
    assert off==len(events)
    complexity(keys,logs)
    ctrl=keys[:2]+["mean.196.196.single","mean.392.392.single","mean.98.294.nested","phase.98.294.nested"]
    results("DINO52d",run,info,uuid,nobs,items,logs,hardware,metrics((base,split),keys),ctrl,
            delivery="Positive ordered 2048 delivery. D37 native lookup and D52 two intervals of four layers.")


if __name__=="__main__":
    main()
