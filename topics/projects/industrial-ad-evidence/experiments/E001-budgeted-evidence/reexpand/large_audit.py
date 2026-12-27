"""DINO48d. Replay event order, masks, reported pixels, FP32 retrieval and cost."""
import csv
import numpy as np
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl
from contrast.score import P
from reexpand.audit import complexity,fractions,output
from reexpand.large import members
from reexpand.large_live import target,verify,plan
from reexpand.large_pair import code
from reservoir.audit_live import records,check_work,results
from scorecard import parents,read


def account(v,size,front,r):
    expected=check_work(dict(v,dots=v["lookup"]),(r.side,size,"tile" if size==32 else "hybrid"))
    n=(r.side//14)**2
    span=r.end-r.begin
    pos=n*(r.stop-span)+(784+3*r.k)*span
    att=(n+1)**2*(r.stop-span)+(785+3*r.k)**2*span
    early=4*n*front
    expected["dots"]+=early
    expected["local_dots"]+=early
    assert (v["early"],v["layer_positions"],v["attention_pairs"])==(early,pos,att)
    return expected


def metrics(run,keys):
    out={p:{} for p in P}
    with parent_file(run,"by.csv").open() as f:
        for r in csv.DictReader(f):
            k=r["arm"]
            if k not in keys or int(r["offset"]):
                continue
            vals={name:float(r[name]) for name in ("m14","m14_half","m14_cover","win","roc05","roc05_half")}
            for a,b in (("T_micro","micro"),("T_fp","fp"),("T_half","half2048")):
                vals[b]=float(r[a])
            out[r["product"]][k]=vals
    assert all(sorted(d)==sorted(keys) for d in out.values())
    return out


def main():
    from reviewpath.audit import reconstruct
    run,score=parents()[:2]
    uuid,nobs=exclusive(run)
    info=read(run)
    size=info["size"]
    jobs=info["jobs"]
    routes={code(k,f,size):(f,r) for (k,f),r in plan(size).items()}
    keys=list(routes)
    assert keys==info["keys"] and not info["probe"] and info["batch"]==1 and info["warm"]==10
    assert jobs[0]==read(score)["inputs"][0]
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==1072*len(keys)
    off=0
    logs=[];items=[];hardware=[]
    for p in P:
        expired()
        rows,h,refs=members(info["pool"],p,0)
        dev=rows[16:]
        ids=[r["id"] for r in rows+h]
        refids=[r["id"] for r in refs]
        baseline=target(p,ids,refids,jobs,size)
        meta=read(run,p+".json")
        assert meta["train"]==ids[:16] and meta["refs"]==refids[:size] and meta["ids"]==ids[16:len(rows)]
        outputs=reconstruct(p,run)
        cache={};seen=set()
        for k in keys:
            w=meta["setup"][k]
            np.testing.assert_array_equal(w["scores"],baseline[k][0][:16])
            hardware.append(dict(product=p,arm=k,unique_lists=len(outputs),resident_mib=meta["resident_mib"],
                bank_mib=w["bank_mib"],fit_ms=1000*w["fit"]["seconds"],build_ms=1000*w["build"]["seconds"]))
        def audit(k,v,i):
            verify(v,baseline[k],i)
            return account(v,size,*routes[k])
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
    results("DINO48d",run,info,uuid,nobs,items,logs,hardware,metrics(score,keys),keys[:4],
            delivery="Host RGB to alarm and positive ordered 2048. Single size per card. All delivered outputs rebuilt.")


if __name__=="__main__":
    main()
