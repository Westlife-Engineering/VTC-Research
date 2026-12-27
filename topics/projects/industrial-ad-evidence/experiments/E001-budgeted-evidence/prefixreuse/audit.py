"""Score on the fixed MF01 pilot after both B1 passes have been recorded."""
import sys
import numpy as np
from common import OUT,parent_file,read_jsonl,save
from multitask.grade import TASK,item,verify_selection
from multitask.panel import panel
from scorecard import parents,read,table,metric,dump_metrics

MODES=("batch","standalone","reuse")


def grade(r,old,events,cfg,methods):
    results=[]
    costs=[]
    queries=[]
    caches=[]
    assert old["id"]==r["id"]
    verify_selection(old)
    total=len(r["questions"])
    for rev,event in enumerate(events):
        assert event["rev"]==rev and event["id"]==r["id"] and event["qids"]==old["questions"]
        for a in methods:
            d=event["arm"][a]
            assert d["info"]==events[0]["arm"][a]["info"]
            k=len(old["arms"][a]["selected"])
            pre=d["info"][0]["pre"]
            kv=d["reuse"]["kv"]
            length=pre+k
            assert kv["layers"]==36 and kv["shape"]==[1,2,length,128]
            assert kv["storage_tensors"]==72 and kv["storage"]==kv["allocated"]==kv["logical"]==length*36864
            assert kv["digest"]==events[0]["arm"][a]["reuse"]["kv"]["digest"]
            caches.append(dict(arm=a,rev=rev,layers=36,kv_pairs=36,keys=36,values=36,batch=1,kv_heads=2,
                      pre=pre,visual=k,length=length,head_dim=128,bytes=kv["storage"],allocated=kv["allocated"],peak=kv["peak"]))
            basic=dict(arm=a,rev=rev,n=total,source=r["source"],status=r["status"])
            for mode in MODES:
                shared=mode=="reuse"
                part=d[mode]
                visual=event["query_ms"] if a=="full" else event["prepare_ms"]+event["selector_ms"]
                startup=event["stub_ms"] if shared else 0
                build=part["prefix_ms"] if shared else 0
                prep=sum(event["template_ms"])
                if mode=="batch":
                    compute=part["ms"]
                    peak=part["peak"]
                else:
                    arr=part["requests"]
                    assert len(arr)==total
                    compute=sum(t["clock"]["ms"] for t in arr)
                    peak=max([t["clock"]["peak"] for t in arr]+([kv["peak"]] if shared else []))
                    for j,req in enumerate(arr):
                        other=events[0]["arm"][a][mode]["requests"][j]
                        assert req["answer"]==other["answer"] and req["digest"]==other["digest"]
                        pos=d["info"][j]
                        assert pos["prefix"]==length and pos["tail"]+length==pos["total"]
                        clock=req["clock"]
                        assert clock["length"]==pos["total"]+len(req["answer"]["tokens"])-1
                        first=j==(total-1 if rev else 0)
                        questions=dict(**basic,mode=mode,j=j,first=first,task=TASK[r["questions"][j]["task"]],
                             input=pos["tail"] if shared else pos["total"],prefix=length if shared else 0,
                             logical=pos["total"],generated=len(req["answer"]["tokens"]),
                             **clock,template_ms=event["template_ms"][j],
                             answer_ms=clock["ms"]+event["template_ms"][j]+(startup+build if first else 0))
                        queries.append(questions)
                costs.append(dict(**basic,mode=mode,vision=visual,stub=startup,build=build,text=prep,
                    requests=compute,lm=build+compute,prepared=build+compute+prep+startup,
                    sum_ms=visual+startup+build+compute+prep,peak=peak))
    for a in methods:
        arm=events[0]["arm"][a]
        for j,q in enumerate(r["questions"]):
            oldans=old["arms"][a]["answers"][j]
            new=[arm[m]["requests"][j]["answer"] for m in MODES[1:]]
            task=TASK[q["task"]]
            if task=="ad":
                task+=".bad" if r["status"]=="abnormal" else ".good"
            vals=[item(q,ans,cfg["tokens"]) for ans in (oldans,*new)]
            delta=arm["diff"][j]
            assert delta["identical"]==(arm["standalone"]["requests"][j]["digest"]==arm["reuse"]["requests"][j]["digest"])
            assert delta["top"]==(new[0]["tokens"][0]==new[1]["tokens"][0])
            for m,i in enumerate(MODES):
                ans=(oldans,*new)[m]
                base=new[0]
                results.append(dict(arm=a,mode=i,task=task,source=r["source"],status=r["status"],j=j,
                    **vals[m],changed=vals[m]["resp"]!=vals[1]["resp"],raw_changed=ans["tokens"]!=base["tokens"],
                    first_changed=ans["tokens"][0]!=base["tokens"][0],
                    max_letter=np.max(abs(np.array(ans["scores"])-base["scores"])),
                    margin_shift=vals[m]["margin"]-vals[1]["margin"],won=vals[m]["hit"]>vals[1]["hit"],
                    lost=vals[m]["hit"]<vals[1]["hit"],**delta))
    return results,costs,queries,caches


def run_audit(job):
    cfg=read(job)
    old=read_jsonl(parent_file(cfg["base"],"answers.jsonl"))
    rows=panel(cfg["panel"],"pilot")[:cfg["items"]]
    assert read(cfg["base"])["tokens"]==cfg["tokens"]
    events=read_jsonl(parent_file(job,"events.jsonl"))
    n=len(rows)
    assert len(events)==n*2
    raw=[]
    costs=[]
    requests=[]
    caches=[]
    methods=cfg["arms"]
    for idx,r in enumerate(rows):
        for dest,values in zip((raw,costs,requests,caches),grade(r,old[idx],[events[idx],events[-1-idx]],cfg,methods),strict=True):
            dest.extend(dict(i=idx,**z) for z in values)
    return cfg,raw,costs,requests,caches


def avg(x,k):
    return np.mean([t[k] for t in x])


def q95(x,k):
    return np.quantile([t[k] for t in x],.95)


def main():
    job=parents()[2]
    cfg,raw,costs,requests,caches=run_audit(job)
    methods=cfg["arms"]
    accuracy=[]
    durations=[]
    by_query=[]
    storage=[]
    paired=[]
    N=cfg["items"]
    strata=[v["source"] for v in costs if v["mode"]=="batch" and v["rev"]==0 and v["arm"]=="full"]
    rng=np.random.default_rng(91001)
    draws=np.concatenate([rng.choice(g,size=(4096,len(g))) for g in
        [np.flatnonzero(np.array(strata)==s) for s in sorted(set(strata))]],axis=1)
    assert draws.shape==(4096,N)
    for a in methods:
        stored=[z for z in caches if z["arm"]==a]
        assert len(stored)==2*N
        c=stored[0]
        assert all(all(r[k]==c[k] for k in c if k not in ("i","rev","peak")) for r in stored)
        storage.append({k:v for k,v in c.items() if k not in ("i","rev","peak")})
        for mode in MODES:
            score=[z for z in raw if z["arm"]==a and z["mode"]==mode]
            assert len(score)==cfg["questions"]
            for kind in ("all","abnormal","normal",*sorted(set(t["task"] for t in score))):
                s=[t for t in score if kind=="all" or kind==t["task"] or kind==t["status"]]
                if not s:
                    continue
                unique=set(t["i"] for t in s)
                row=dict(arm=a,mode=mode,scope=kind,items=len(unique),questions=len(s),
                     complete=sum(all(t["hit"] for t in s if t["i"]==i) for i in unique),
                     margin=avg(s,"margin"),mean_abs_dmargin=np.mean([abs(t["margin_shift"]) for t in s]),
                     max_letters=max(t["max_letter"] for t in s))
                for k in ("hit","valid","strict","token","limit","tie","changed","raw_changed","first_changed","won","lost"):
                    row[k]=sum(t[k] for t in s)
                if mode=="reuse":
                    row.update(equal_z=sum(t["identical"] for t in s),max_z=max(t["peak"] for t in s),mae_z=avg(s,"mean"))
                accuracy.append(row)
            for rev in (-1,0,1):
                use=lambda z:z["mode"]==mode and z["arm"]==a and rev in (-1,z["rev"])
                s=list(filter(use,costs))
                count=sum(t["n"] for t in s)
                record=dict(arm=a,mode=mode,rev=rev,n=len(s),answers=count,
                       **{k:avg(s,k) for k in ("vision","stub","build","text","requests","lm","prepared","sum_ms")},
                       p95=q95(s,"sum_ms"),lm_each=sum(t["lm"] for t in s)/count,
                       all_each=sum(t["sum_ms"] for t in s)/count,peak=max(t["peak"] for t in s))
                durations.append(record)
                if mode!="batch":
                    q=list(filter(use,requests))
                    assert len(q)==count
                    for group in ("all","first","later"):
                        z=[v for v in q if group=="all" or v["first"]==(group=="first")]
                        by_query.append(dict(arm=a,mode=mode,rev=rev,scope=group,n=len(z),
                            **{k:avg(z,k) for k in ("input","logical","generated","prefill_ms","generate_ms","ms",
                              "template_ms","answer_ms","extra")},p95=q95(z,"answer_ms")))
        for a1,b in (("reuse","standalone"),("batch","standalone"),("reuse","batch")):
            for k in ("lm","prepared","sum_ms"):
                def series(m):
                    s=[t for t in costs if t["mode"]==m and t["arm"]==a]
                    return np.array([avg([r for r in s if r["i"]==i],k) for i in range(N)])
                z=series(a1)-series(b)
                lo,hi=np.quantile(z[draws].mean(1),[.025,.975])
                paired.append(dict(arm=a,mode=a1,ref=b,field=k,ms=z.mean(),lo=lo,hi=hi,faster=(z<0).sum()))
    for name,records in dict(raw=raw,clocks=costs,requests=requests,statistics=accuracy,
                          times=durations,by_query=by_query,cache=storage,differences=paired).items():
        table(name+".csv",records)
    dump_metrics([metric("MI01","mmad",v["arm"]+"."+v["mode"],"hit",v["hit"],"answers","statistics.csv") for v in accuracy if v["scope"]=="all"])
    save("summary.json",dict(job=job,probe=cfg["probe"],items=N,questions=cfg["questions"],arms=methods,draws=4096,seed=91001))


if __name__=="__main__":
    main()
