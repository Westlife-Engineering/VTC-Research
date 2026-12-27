"""NI02. Same-content relative distance diagnostics, paired by the frozen image pair."""
from collections import defaultdict
import sys

import numpy as np
from common import parent_file,read_jsonl,save,sha
from crossdensity.compare import measure
from crossdensity.layout import jobs
from crossdensity.positions import ARMS,TASKS,EFFECTS,pilot,positions
from multitask.grade import bootstrap
from scorecard import dump_metrics,metric,parents,read,table


def load(mode):
    frozen,_,mv,geometry,raw1,raw2,baseline,tests,first=parents()[:9]
    assert read(tests)["tests"]==7 and read(baseline)["inputs"][6:8]==[raw1,raw2]
    if mode=="all":
        other,early=parents()[9:11]
        assert read(early)["go"] and read(early)["inputs"][:9]==parents()[:9]
    runs=[first] if mode=="pilot" else [first,other]
    uids={}
    tokens=read(mv)["tokens"]
    for rid in runs:
        cfg=read(rid)
        assert cfg["inputs"][:7]==parents()[:7] and cfg["tokens"]==tokens and cfg["arms"]==list(ARMS)
        rows=read_jsonl(parent_file(rid,"shift.jsonl"))
        assert len(rows)==cfg["n"]
        for r in rows:
            assert r["uid"] not in uids
            uids[r["uid"]]=(cfg["part"],r["cases"])
    original={z["uid"]:z for rid in (raw1,raw2) for z in read_jsonl(parent_file(rid,"density.jsonl"))}
    core={z["uid"] for z in read_jsonl(parent_file(geometry,"locked.jsonl")) if z["summary"]["core"]}
    data=[]
    for d,rs in jobs(frozen):
        if d["task"] not in TASKS or (mode=="pilot" and not pilot(d)):
            continue
        uid=d["uid"]
        part,cases=uids.pop(uid)
        assert pilot(d)==(part=="pilot")
        src=original[uid]
        v={}
        for name in ARMS:
            expected=np.tile(np.arange(max(src["text"])+144),(2,1))
            for i,t in enumerate(src["text"]):
                expected[i,:t+144]=positions(name,src["prefix"],t)
            for u,r in zip(cases,src["cases"],strict=True):
                assert u["image"]==r["image"] and u["content"]==r["arms"]["mean"]["content"]
                arm=u["arms"][name]
                assert sha(expected.tobytes())==arm["pos"]
                if name in ("mean","tight_mean"):
                    assert all(arm[k]==r["arms"][name][k] for k in arm)
            v[name]=measure(d["views"],[u["arms"][name] for u in cases],tokens)
        effects={k:v[a]["evidence"]-v[b]["evidence"] for k,(a,b) in EFFECTS.items()}
        assert effects["joint"]==effects["visual"]+effects["after"]
        assert effects["right_left"]==effects["before"]+effects["translate"]+effects["after"]
        # Whole shift has identical theoretical relative positions.
        dev=[(r["arms"]["tight_mean"],r["arms"]["shift_all"]) for r in cases]
        audit=dict(changed=sum(a!=b for x,y in dev for a,b in zip(x["top"],y["top"])),
                   max_letter=max(abs(np.subtract(x["scores"],y["scores"])).max() for x,y in dev),
                   delta=abs(effects["translate"]))
        data.append((d,part,uid in core,v,audit))
    assert not uids and len(data)==(20 if mode=="pilot" else 80)
    return data


def main():
    mode=sys.argv[1]
    assert mode in ("all","pilot")
    data=load(mode)
    readings=[]
    summary=[]
    contrasts=[]
    audits=[]
    metrics=[]
    gate={}
    for phase in (("pilot",) if mode=="pilot" else ("all","pilot","rest")):
        sets=defaultdict(dict)
        for task in ((*TASKS,"core") if phase=="all" else TASKS):
            subset=[(d,v,ck) for d,p,c,v,ck in data if phase in ("all",p) and
                    (task==d["task"] or (task=="core" and c))]
            n=len(subset)
            assert n==(19 if task=="core" else {"pilot":10,"rest":30,"all":40}[phase])
            groups=[d["source"] for d,v,ck in subset]
            # Offset random draws between tasks with independent strata labels.
            pools=[(d,v,ck) for d,p,c,v,ck in data if phase in ("all",p)]
            if task=="core":
                ix=bootstrap(groups)
            else:
                strata=[d["task"]+"/"+d["source"] for d,v,ck in pools]
                draws=bootstrap(strata)
                eligible=np.flatnonzero([d["task"]==task for d,v,ck in pools])
                ix=np.searchsorted(eligible,draws[:,np.isin(draws[0],eligible)])
                assert ix.shape==(4096,n)
            info=dict(phase=phase,task=task,n=n)
            audits.append(dict(**info,changed=sum(ck["changed"] for d,v,ck in subset),
                      max_letter=max(ck["max_letter"] for d,v,ck in subset),
                      max_d=max(ck["delta"] for d,v,ck in subset),avg_abs=np.mean([ck["delta"] for d,v,ck in subset])))
            for arm in ARMS:
                fields={k:(np.mean if k in ("evidence","abs_d","mass","bias","first_order","swap_order") else sum)(
                         [v[arm][k] for d,v,ck in subset]) for k in subset[0][1][arm]}
                readings.append(dict(**info,arm=arm,**fields))
            for name,(a,b) in EFFECTS.items():
                for k in ("evidence","sepboth","hits","strict","four"):
                    arr=np.array([v[a][k]-v[b][k] for d,v,ck in subset])
                    f=np.mean if k=="evidence" else np.sum
                    delta=f(arr)
                    sampling=f(arr[ix],1)
                    sets[(name,k)][task]=(delta,sampling)
                    lo,hi=np.percentile(sampling,[2.5,97.5])
                    summary.append(dict(**info,name=name,measure=k,delta=delta,lo=lo,hi=hi,
                                        up=(arr>0).sum(),down=(arr<0).sum()))
                    if k=="evidence" and name=="joint" and phase=="pilot":
                        gate[task]=float(delta)
                    if k=="evidence" and phase==mode and name in ("visual","after","before"):
                        metrics.append(metric("mmad.NI02."+task,"mmad","LLaVA7."+name,
                                              "response",delta,"logit",mode+"_movement.csv"))
        for (name,k),pair in sets.items():
            a,x=pair["class"]
            b,y=pair["loc"]
            lo,hi=np.percentile(x-y,[2.5,97.5])
            contrasts.append(dict(phase=phase,name=name,measure=k,delta=a-b,lo=lo,hi=hi))
            if phase=="pilot" and k=="evidence" and name in ("visual","after","before"):
                gate[name]=float(a-b)
    go=(gate["loc"]<0 or gate["class"]>0) and max(abs(gate[k]) for k in ("visual","after","before"))>=.04
    if mode=="all":
        assert gate==read(parents()[10])["gate"] and go
    for name,rows in (("responses",readings),("movement",summary),("contrast",contrasts),("shift",audits)):
        table(mode+"_"+name+".csv",rows)
    dump_metrics(metrics)
    save("summary.json",dict(model="LLaVA7",inputs=parents(),n=len(data),gate=gate,go=go,bootstrap=4096,seed=2481))


if __name__=="__main__":
    main()
