"""DINO76d. Verify balanced per-item rotation, dense predictions and pixel lists."""
from collections import Counter,defaultdict
import csv
import numpy as np
from accelerated.verify import exclusive
from allocationtest.live import KEYS,ROUTES,NATIVE,dense
from common import expired,parent_file,read_jsonl
from contrast.score import P
from reexpand.audit import account,complexity,fractions,output
from reexpand.service import verify
from reservoir.audit_live import results
from reviewpath.audit import reconstruct
from scorecard import parents,read,table
from shiftphase.design import sources

VAR={"slot","ms","cpu_ms","phase","above_mib","peak_mib","reserved_mib"}


def reference(hist,sim):
    out={p:{} for p in P}
    for job in (hist,sim):
        with parent_file(job,"by.csv").open() as f:
            for r in csv.DictReader(f):
                k=r["arm"]
                if k not in KEYS or r["fold"]!="0" or ((k==NATIVE.name)!=(job==hist)):
                    continue
                v={q:float(r[q]) for q in ("m14","m14_half","roc05","win","tie")}
                for q in ("tp","fp","micro","half2048","half512"):
                    v[q]=float(r["T_"+q])
                assert k not in out[r["product"]]
                out[r["product"]][k]=v
    assert all(set(out[p])==set(KEYS) for p in P)
    return out


def cost(k,v):
    r=ROUTES[k]
    expected={"A":3136*32,"P":16*784,"C":4*784,"F":0,"s":0}[k[0]]
    assert expected==v["early"] and v["dots"]==v["lookup"]+expected
    same=3136*32 if r.begin else 0
    a=account(v|dict(early=same,dots=v["lookup"]+same),r)
    a["dots"]+=expected-same
    a["local_dots"]+=expected-same
    assert all(v[j]==a[j] for j in v.keys()&a.keys())
    return a


def check(events,dev,p,truth):
    entries=defaultdict(list)
    offset=0
    seen={}
    balance=Counter()
    for phase in ("warm","forward","reverse"):
        n=10 if phase=="warm" else len(dev)
        rev=phase=="reverse"
        for i in (reversed(range(n)) if rev else range(n)):
            arr=events[offset:offset+8]
            order=[KEYS[(i+P.index(p)+d)%8] for d in (0,1,-1,2,-2,3,-3,4)]
            assert [v["arm"] for v in arr]==(order[::-1] if rev else order)
            for slot,v in enumerate(arr):
                k=v["arm"]
                assert (v["slot"],v["phase"],v["product"],v["index"],v["id"])==(slot,phase,p,i,dev[i]["id"])
                pred={a:b for a,b in v.items() if a not in VAR}
                assert seen.setdefault((k,i),pred)==pred
                assert v["cpu_ms"]>0 and np.isfinite(v["ms"]) and v["ms"]>0
                verify(v,truth[k],i)
                usage=cost(k,v)
                if phase!="warm":
                    entries[k,i].append(v|usage)
                    if slot and i<len(dev)//8*8:
                        balance[arr[slot-1]["arm"],k]+=1
                offset+=1
    assert len(balance)==56 and set(balance.values())=={2*(len(dev)//8)}
    assert len(entries)==len(dev)*8 and all(len(x)==2 for x in entries.values())
    return entries,offset


def differences(logs):
    out=[]
    for group in ("all",*P):
        base=[r for r in logs if r["arm"]=="AA" and group in ("all",r["product"])]
        for k in KEYS:
            test=[r for r in logs if r["arm"]==k and group in ("all",r["product"])]
            assert [r["id"] for r in base]==[r["id"] for r in test]
            flag=np.array([[a["alert"],b["alert"]] for a,b in zip(base,test,strict=True)])
            delta=np.array([[b[h]-a[h] for h in ("forward","reverse")] for a,b in zip(base,test,strict=True)])
            for rule,m in (("all",np.ones(len(base),bool)),("both",flag.sum(1)==2),
                           ("neither",flag.sum(1)==0),("different",flag.sum(1)==1)):
                if m.any():
                    d=delta[m]
                    out.append(dict(product=group,arm=k,rule=rule,n=int(m.sum()),mean=d.mean(),
                                    forward=d[:,0].mean(),reverse=d[:,1].mean(),median=np.median(d.mean(1)),
                                    faster=(d.mean(1)<0).sum()))
    table("difference.csv",out)


def main():
    pool,pre,history,run,source=parents()[:5]
    uuid,nobs=exclusive(run)
    cfg=read(run)
    assert cfg["keys"]==list(KEYS) and not cfg["probe"] and cfg["products"]==list(P)
    assert read(source)["source"]==cfg["job"] and read(history)["jobs"][-2]==cfg["nat"]
    assert read(source)["pool"]==pool and cfg["warm"]==10 and cfg["batch"]==1
    controls=reference(history,source)
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert cfg["events"]==len(events)==1072*8
    parts=sources(read(cfg["job"])["jobs"][0])
    start=0
    items=[];logs=[];hardware=[]
    for p in P:
        expired()
        rows,refs=parts[p]
        dev=rows[16:]
        truth=dense(cfg["job"],cfg["nat"],p,rows,refs)
        meta=read(run,p+".json")
        for field,group in (("train",rows[:16]),("ids",dev),("refs",refs)):
            assert meta[field]==[r["id"] for r in group]
        for k in KEYS:
            np.testing.assert_array_equal(meta["setup"][k],truth[k][0][:16])
        block,n=check(events[start:],dev,p,truth)
        start+=n
        cache={};seen=set()
        outputs=reconstruct(p,run)
        for i,r in enumerate(dev):
            mask=fractions(r)
            for k in KEYS:
                logs.append(output(p,r,k,block[k,i],mask,outputs,cache,seen))
        assert seen==set(outputs)
        hardware.append(dict(product=p,unique_lists=len(outputs),resident_mib=meta["resident_mib"],
                fit_ms=1000*meta["fit"]["seconds"],build_ms=1000*meta["build"]["seconds"]))
        items+=dev
        print(p,start,len(outputs),flush=True)
    assert start==len(events)
    complexity(KEYS,logs)
    differences(logs)
    results("DINO76d",run,cfg,uuid,nobs,items,logs,hardware,controls,["AA",NATIVE.name],
            delivery="Shared stages, alternate query selector, exact positive 2048 pixel lists. Per-item rotation and reverse.")
if __name__=="__main__":
    main()
