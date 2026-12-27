"""D44d. Reconstruct the balancing design, compare to every old output and retime."""
from collections import Counter, defaultdict
import numpy as np
from accelerated.verify import exclusive
from accelerated.tail import bootstrap
from common import expired, parent_file, read_jsonl
from compactlive.paths import BASE, KEYS, OPTIONS, expected
from compactlive.audit import counts,measure,breakdown
from contrast.score import P
from evidence.verify import groups
from mapfusion.audit import paired
from reexpand.audit import complexity, fractions, output
from reexpand.service import verify
from reservoir.audit_live import brief,results
from reviewpath.audit import reconstruct
from scorecard import parents, read, table

REFERENCES=(BASE.name,"98.EE","392.EE","98.CC","392.CC")
IGNORE={"phase","peak_mib","reserved_mib","above_mib","ms","cpu_ms","frame","position",
        "previous","following","same_image","revisit","seq"}


def invariant(event):
    return {k:v for k,v in event.items() if k not in IGNORE}


def assemble(p,dev,arr,old,target):
    n=len(dev)
    a,b=("same","shift") if P.index(p)%2==0 else ("shift","same")
    phases=["warm",a+".forward",b+".forward",b+".reverse",a+".reverse"]
    series=defaultdict(list)
    recent={}
    prev=None
    offset=0
    balance=defaultdict(Counter)
    for phase in phases:
        steps=10 if phase=="warm" else n
        reverse=phase.endswith("reverse")
        shifted=phase.startswith("shift")
        name=phase.split(".")[0]
        for j in range(steps):
            row=steps-1-j if reverse else j
            group=arr[offset:offset+7]
            expected_order=[KEYS[(row+P.index(p)+delta)%7] for delta in (0,1,-1,2,-2,3,-3)]
            assert [v["arm"] for v in group]==expected_order[::(-1 if reverse else 1)]
            assert len({v["id"] for v in group})==(7 if shifted else 1)
            for col,v in enumerate(group):
                k=v["arm"]
                i=(row+(KEYS.index(k)*n//7 if shifted else 0))%n
                assert v["phase"]==phase and v["product"]==p and v["index"]==i and v["id"]==dev[i]["id"]
                assert (v["seq"],v["frame"],v["position"])==(offset,row,col)
                assert v["previous"]==(prev["arm"] if prev else None)
                assert v["same_image"]==(prev is not None and v["id"]==prev["id"])
                assert v["revisit"]==(offset-recent[i] if i in recent else None)
                assert v["following"]==(arr[offset+1]["arm"] if j*7+col+1<7*steps else None)
                recent[i]=offset
                if col:
                    assert v["same_image"]== (not shifted)
                    if row<n//7*7:
                        balance[name][v["previous"],k]+=1
                assert v["ms"]>0 and v["cpu_ms"]>0 and np.isfinite(v["ms"])
                verify(v,target[k],i)
                assert invariant(v)==old[p,k,i]
                account=counts(k,v)
                assert all(v[x]==account[x] for x in account.keys()&v.keys())
                if phase!="warm":
                    series[name,k,i].append(v|account|dict(phase=phase.split(".")[1]))
                prev=v
                offset+=1
    assert offset==len(arr) and len(series)==2*n*7
    for name in ("same","shift"):
        assert len(balance[name])==42 and set(balance[name].values())=={2*(n//7)}
    return series


def order_stats(events,logs,items):
    d=[v for v in events if v["phase"]!="warm"]
    rows=[];by=[];modes=[];carry=[]
    counts_=bootstrap(items)
    for k in KEYS:
        times={}
        for name in ("shift","same"):
            g=[v for v in d if v["arm"]==k and v["phase"].startswith(name)]
            assert len(g)==1012
            z=[v for v in logs[name] if v["arm"]==k]
            assert [v["id"] for v in z]==[x["id"] for x in items]
            x=np.asarray([[v["forward"],v["reverse"]] for v in z])
            times[name]=x.mean(1)
            rows.append(dict(regime=name,sd_ms=x.std(ddof=1),
                          mean_abs_pass_diff=np.abs(x[:,0]-x[:,1]).mean(),**brief(z,"all")))
            for p in P:
                u=[v for v in z if v["product"]==p]
                by.append(dict(regime=name,**brief(u,p)))
            for col,kind,members in ((0,"start",[v for v in g if v["position"]==0]),
                                (1,"later",[v for v in g if v["position"]>0])):
                for previous in ((None,*KEYS) if col else (None,)):
                    subset=[v for v in members if previous is None or v["previous"]==previous]
                    if not subset:
                        continue
                    y=np.asarray([v["ms"] for v in subset])
                    carry.append(dict(regime=name,arm=k,slot=kind,predecessor=previous or "all",
                          n=len(y),same=sum(v["same_image"] for v in subset),mean=y.mean(),
                          sd=y.std(ddof=1),p95=np.percentile(y,95)))
        diff=times["same"]-times["shift"]
        lo,hi=np.percentile(counts_@diff/len(items),[2.5,97.5])
        modes.append(dict(arm=k,same_minus_shift_ms=diff.mean(),lo=lo,hi=hi))
    table("passes.csv",rows)
    table("orders.csv",by)
    table("predecessor.csv",carry)
    table("repeat.csv",modes)
    diffs,scenarios=paired(logs["same"],items,KEYS,REFERENCES)
    table("same.csv",diffs)
    table("same_scenarios.csv",scenarios)


def main():
    run,prior=parents()[:2]
    uuid,nobs=exclusive(run)
    assert uuid==exclusive(prior)[0]
    info=read(run)
    assert info["mixed"] and not info["probe"] and info["batch"]==1 and info["warm"]==10
    assert info["jobs"]==read(prior)["jobs"] and info["keys"]==list(KEYS)
    assert info["options"]=={k:[r.name,h] for k,(r,h) in OPTIONS.items()}
    old={(v["product"],v["arm"],v["index"]):invariant(v)
            for v in read_jsonl(parent_file(prior,"latency.jsonl")) if v["phase"]=="forward"}
    assert len(old)==506*7
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["events"]==2084*7
    logs={"same":[],"shift":[]};items=[];hardware=[];measures={};off=0
    for p in P:
        expired()
        rows,h,g,refs=groups(p)
        dev=rows[16:]
        meta=read(run,p+".json")
        ids=[r["id"] for r in rows+h]
        refids=[r["id"] for r in refs]
        assert meta["train"]==ids[:16] and meta["refs"]==refids and meta["ids"]==ids[16:len(rows)]
        baseline=expected(p,ids,refids,info["jobs"])
        measures[p]=measure(p,rows,g,baseline,info["jobs"])
        for k in KEYS:
            np.testing.assert_array_equal(meta["setup"][k],baseline[k][0][:16])
        outputs=reconstruct(p,run)
        cache={};seen=set()
        hardware.append(dict(product=p,unique_lists=len(outputs),resident_mib=meta["resident_mib"],
                 fit_ms=1000*meta["fit"]["seconds"],build_ms=1000*meta["build"]["seconds"]))
        length=7*(10+4*len(dev))
        series=assemble(p,dev,events[off:off+length],old,baseline)
        off+=length
        for i,r in enumerate(dev):
            mask=fractions(r)
            for k in KEYS:
                for name in logs:
                    assert len(series[name,k,i])==2
                    logs[name].append(output(p,r,k,series[name,k,i],mask,outputs,cache,seen))
        assert seen==set(outputs)
        items+=dev
        print(p,off,len(seen),flush=True)
    assert off==len(events)
    order_stats(events,logs,items)
    complexity(KEYS,logs["shift"])
    breakdown(logs["shift"])
    results("DINO44d",run,info,uuid,nobs,items,logs["shift"],hardware,measures,REFERENCES,
        delivery="Primary shift Williams rows, same-RGB secondary. 14588 events include both, 3542 item-arm pairs common. Exact c2.")


if __name__=="__main__":
    main()
