"""DINO58c. Rebuild every full score, cutoff, gate and positive output."""
import numpy as np
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl,sha
from contrast.score import P
from reexpand.audit import complexity,fractions,output
from reexpand.folds import data
from reexpand.stop_live import KEYS,LAST,DYN,route,archive
from reexpand.stream_audit import workload
from reservoir.audit_live import records,results
from reviewpath.audit import reconstruct
from reviewpath.live import style
from mapfusion.subpixel import SUB
from scorecard import parents,read,table


def conditions(k,raw,baseline,forced):
    y=baseline[0]
    stop=16+len(forced)
    assert stop<=len(y)-56
    sample=y[-56:-26]
    limit=None
    if k in DYN and k!="always":
        n=int(k[-1])
        limit=np.partition(raw[:16],n-1)[n-1]
        take=forced if k=="random4" else raw[16:stop]>limit
        if k.startswith("refit"):
            sample=np.where(raw[-56:-26]>limit,sample,-4.)
    else:
        take=np.ones(stop-16,bool)
    cut=float(np.partition(sample,28)[28])
    score=np.where(take,y[16:stop],-4.)
    pred=score>cut
    assert np.all(pred<=take) and np.isfinite(cut)
    return take,cut,limit,pred


def verify(k,v,i,controls,b,raw,prior):
    go,cut,limit,pred=controls
    assert v["go"]==bool(go[i]) and v["flag"]==bool(pred[i])
    assert v["cut"]==cut and v["rule"]==limit
    r=route(k)
    j=16+i
    if k in DYN:
        assert (v["prefix"],v["signal"])==(sha(prior[j].tobytes()),raw[j])
    else:
        assert v["prefix"] is None and v["signal"] is None
    if not pred[i]:
        assert all(v[q] is None for q in ("center","digest","style","neighborhood","tap"))
    if go[i]:
        s,ix,pt,near,t,_=b
        assert v["score"]==s[j] and v["ix"]==ix[j].tolist()
        if pred[i]:
            assert v["center"]==pt[j].tolist() and v["digest"]
            assert v["style"]==style(pt[j],r.side//14*SUB,"inverse")
            assert v["neighborhood"]==sha(near[j].tobytes()) and v["tap"]==sha(t[j].tobytes())
        return workload(v,r)
    assert not v["flag"] and v["score"] is None and v["ix"]==[-1,-1] and not v["called"] and not v["full"]
    assert v["size"]==8 and v["side"]==784 and v["queries"]==v["lookup"]==v["rounds"]==v["work"]==v["tile"]==0
    assert (v["layer_positions"],v["attention_pairs"],v["early"])==(3*3136,3*3137**2,3136*32)
    return dict(patches=3136,full_queries=0,dots=3136*32,fp16_queries=0,recovered=0,fallback_full=0,
               full=0,rounds=0,local_dots=3136*32)


def rates(logs):
    out=[]
    for name in KEYS:
        for p in ("all",*P):
            d=[r for r in logs if r["arm"]==name and (p=="all" or r["product"]==p)]
            running=np.array([x["go"] for x in d],bool)
            t=np.array([v["tiny"] for v in d],bool)
            y=np.array([v["positive"] for v in d],bool)
            ms=np.array([[v["forward"],v["reverse"]] for v in d])
            out.append(dict(arm=name,product=p,n=len(d),paid=running.sum(),stopped=(~running).sum(),
                         normal_stops=(~running&~y).sum(),positive_stops=(~running&y).sum(),tiny_stops=(~running&t).sum(),
                         go_ms=ms[running].mean() if running.any() else None,stop_ms=ms[~running].mean() if not running.all() else None,
                         mean=ms.mean(),p95=np.percentile(ms,95)))
    table("loads.csv",out)
    table("counts.csv",[r for r in out if r["product"]=="all"])


def main():
    run=parents()[0]
    uuid,nobs=exclusive(run)
    info=read(run)
    assert info["keys"]==list(KEYS) and not info["probe"] and info["warm"]==10 and info["batch"]==1
    assert len(info["jobs"])==4
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==len(KEYS)*1072==info["events"]
    off=0
    logs=[];items=[];hardware=[];measures={};cuts=[]
    for p in P:
        expired()
        rows,h,rest,refs=data(info["pool"],p,0)
        dev=rows[16:]
        meta=read(run,p+".json")
        for k,records_ in (("ids",dev),("train",rows[:16]),("refs",refs),("donors",rest[:30])):
            assert meta[k]==[x["id"] for x in records_]
        baseline,prior=archive(p,info["jobs"],rows,h,rest,refs)
        for k,(s,*_) in baseline.items():
            np.testing.assert_array_equal(meta["setup"][k],s[:16])
            np.testing.assert_array_equal(meta["cal"][k],s[-56:-26])
        assert meta["raw"]==sha(np.concatenate((prior[:16],prior[-56:-26])).tobytes())
        z=np.partition(prior,782,axis=1)[:,-2:].astype(float).mean(1)
        forced=np.random.default_rng(5803+P.index(p)).permutation(z[16:len(rows)]>np.sort(z[:16])[3])
        assert forced.tolist()==meta["forced"]
        controls={k:conditions(k,z,baseline[route(k).name],forced) for k in KEYS}
        for k in DYN:
            take,cut,limit,pred=controls[k]
            assert [limit,cut]==meta["rules"][k]
            cuts.append(dict(arm=k,product=p,paid=take[:len(dev)].sum(),cut=cut,gate=limit,alerts=pred[:len(dev)].sum()))
        for n in (2,4):
            x,y=controls["rank"+str(n)],controls["refit"+str(n)]
            np.testing.assert_array_equal(x[0],y[0])
            assert y[1]<=x[1] and np.all(y[3]>=x[3]) and np.all(x[3]<=controls["always"][3])
        assert np.array_equal(controls["always"][3],controls[LAST.name][3])
        assert controls["rank4"][0][:len(dev)].sum()==controls["random4"][0].sum()
        outputs=reconstruct(p,run)
        cache={};seen=set()
        hardware.append(dict(product=p,unique_lists=len(outputs),resident_mib=meta["resident_mib"],
            fit_ms=1000*meta["fit"]["seconds"],build_ms=1000*meta["build"]["seconds"]))
        def check(k,v,i):
            return verify(k,v,i,controls[k],baseline[route(k).name],z,prior)
        off,items_p=records(events,off,dev,KEYS,p,check)
        for i,r in enumerate(dev):
            mask=fractions(r)
            for k in KEYS:
                row=output(p,r,k,items_p[k,i],mask,outputs,cache,seen)
                row["called"]=row["go"]=int(items_p[k,i][-1]["go"])
                logs.append(row)
        assert seen==set(outputs)
        items+=dev
        measures[p]={k:{} for k in KEYS}
        print(p,len(logs),flush=True)
    assert off==len(events)
    complexity(KEYS,logs)
    rates(logs)
    table("cuts.csv",cuts)
    ctrl=[LAST.name,"rank4","random4","always",KEYS[1],KEYS[3],KEYS[5],KEYS[6],KEYS[7]]
    results("DINO58c",run,info,uuid,nobs,items,logs,hardware,measures,ctrl,
        delivery="Gate floor based on T16. First 30 donor scores set cut. Calls count tails, stops return no reported score or center.")


if __name__=="__main__":
    main()
