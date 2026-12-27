"""DINO57c. Verify progressive contraction timing, full outputs and lookup specificity."""
import numpy as np
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl
from contrast.score import P
from evidence.verify import groups
from reexpand.audit import account,complexity,fractions,output
from reexpand.service import verify
from reexpand.split_audit import metrics,work
from reexpand.stage import Route
from reexpand.stream_live import plan,dense
from reexpand.streamline import Decrease,switch
from reservoir.audit_live import records,results
from reviewpath.audit import reconstruct
from scorecard import parents,read


def workload(v,r):
    if not isinstance(r,Decrease):
        return work(v,r)
    fixed=Route(784,11,3,11,r.ks[0],"mean")
    d=account(dict(v,layer_positions=fixed.depth_cost,attention_pairs=fixed.attention_cost),fixed)
    widths=[3136]*3+[4*n+(784-n) for n in r.ks]
    assert sum(widths)==v["layer_positions"] and sum((w+1)**2 for w in widths)==v["attention_pairs"]
    return d


def main():
    run,base,check=parents()[:3]
    uuid,nobs=exclusive(run)
    info=read(run)
    cfg=read(check)
    assert read(base)["job"]==info["jobs"][0] and cfg["jobs"][:2]==info["jobs"][3:5]
    assert read(cfg["old"])["source"][0]==info["jobs"][2]
    choices=plan(info["jobs"])
    routes={r.name:r for r in choices}
    keys=list(routes)
    assert keys==info["keys"] and len(keys)==len(choices)==19
    assert not info["probe"] and info["batch"]==1 and info["warm"]==10
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==len(keys)*1072
    controls=metrics((base,check),[v for v in keys if v!="s672.b11"])
    off=0
    logs=[];items=[];hardware=[]
    for p in P:
        expired()
        rows,h,_,refs=groups(p)
        dev=rows[16:]
        ids=[r["id"] for r in rows+h]
        refids=[r["id"] for r in refs]
        ref=dense(p,choices,ids,refids)
        meta=read(run,p+".json")
        assert meta["train"]==ids[:16] and meta["refs"]==refids and meta["ids"]==ids[16:len(rows)]
        outputs=reconstruct(p,run)
        cache={};seen=set()
        for k in keys:
            np.testing.assert_array_equal(meta["setup"][k],ref[k][0][:16])
        hardware.append(dict(product=p,unique_lists=len(outputs),resident_mib=meta["resident_mib"],
                    fit_ms=1000*meta["fit"]["seconds"],build_ms=1000*meta["build"]["seconds"]))
        def audit(k,v,i):
            verify(v,ref[k],i)
            return workload(v,routes[k])
        off,data=records(events,off,dev,keys,p,audit)
        for i,r in enumerate(dev):
            mask=fractions(r)
            for k in keys:
                logs.append(output(p,r,k,data[k,i],mask,outputs,cache,seen))
        assert seen==set(outputs)
        controls[p]["s672.b11"]={}
        items+=dev
        print(p,off,len(seen),flush=True)
    assert off==len(events)
    complexity(keys,logs)
    ctrl=keys[:7]+[switch(294,98,reset=True).name]
    results("DINO57c",run,info,uuid,nobs,items,logs,hardware,controls,ctrl,
            delivery="Positive ordered 2048 delivery including one contraction chain. 672 through D53 dense, no external continuous metrics.")


if __name__=="__main__":
    main()
