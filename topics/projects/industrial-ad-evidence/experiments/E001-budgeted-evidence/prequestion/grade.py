"""NC01 generated answers and paired controls, clustered by reciprocal donor pairs."""
from collections import defaultdict
import numpy as np
from common import parent_file,read_jsonl,save
from multitask.grade import item,TASK,bootstrap
from prequestion.fixed import pairset
from scorecard import parents,read,table,metric,dump_metrics


def group(data,*keys):
    result=defaultdict(list)
    for r in data:
        result[tuple(r[k] for k in keys)].append(r)
    return result


def avg(g,k):
    return np.mean([t[k] for t in g])


def collect(job):
    cfg=read(job)
    panel=pairset(parents()[0])[:cfg["items"]]
    assert cfg["inputs"][:2]==parents()[:2] and cfg["cap"]==8 and cfg["tokens"]==read(parents()[1])["tokens"]
    events=read_jsonl(parent_file(job,"events.jsonl"))
    assert len(events)==len(panel) and len(events)%2==0
    rows=[]
    cache=[]
    shifts=[]
    nav={}
    for i,(r,event) in enumerate(zip(panel,events,strict=True)):
        assert r["id"]==event["id"] and event["i"]==i and event["swapped"]==i^1
        assert event["common"]==cfg["preamble"]["digest"]
        arms=set()
        for variant,states in event["states"].items():
            mode=variant.split("_")[0]
            for name,kv in states.items():
                cue,fmt,src=name.split(".")
                assert kv["visual"]=={"full":196,"mean":49,"none":0}[fmt]
                n=kv["visual"]+93
                assert kv["pre"]==n
                kept={"word":16,"anchored":92,"live":n}[mode]
                s=kv["meta"]
                assert s["shape"]==[1,2,kept,128] and s["storage"]==s["logical"]==kept*36864
                key=(mode,cue,fmt)
                if src=="wrong":
                    assert s==events[i^1]["states"][variant][cue+"."+fmt+".own"]["meta"]
                if src=="blank":
                    assert s==events[0]["states"][variant][name]["meta"]
                if src=="own":
                    assert s["digest"]!=states[cue+"."+fmt+".wrong"]["meta"]["digest"]
                cache.append(dict(i=i,mode=mode,cue=cue,fmt=fmt,source=src,pre=n,kept=kept,bytes=s["storage"]))
                arms.add(mode+"."+name)
        assert len(arms)==42
        for tag,obs in event["drift"].items():
            cue,fmt,src=tag.split(".")
            for ctrl,shift in obs.items():
                assert 0<shift["all"] and np.isfinite(shift["late"])
                shifts.append(dict(i=i,cue=cue,fmt=fmt,control=ctrl,**shift))
        for j,(question,u) in enumerate(zip(r["questions"],event["requests"],strict=True)):
            assert question["id"]==u["id"] and set(u["answers"])==arms
            task=TASK[question["task"]]
            if task=="ad":
                task+=".bad" if r["status"]=="abnormal" else ".good"
            for name,data in u["answers"].items():
                mode,cue,fmt,src=name.split(".")
                answer=data["answer"]
                scored=item(question,answer,cfg["tokens"])
                z=np.array(answer["scores"][:len(question["options"])],dtype=np.float64)
                gold=ord(question["answer"])-65
                ll=z[gold]-np.logaddexp.reduce(z)
                if src=="blank":
                    # Same cue and identical serialized suffix have no image-dependent value.
                    k=(mode,cue,u["inputs"]["ids"],u["inputs"]["pos"])
                    if k in nav:
                        assert nav[k]==data
                    nav[k]=data
                rows.append(dict(i=i,j=j,pair=i//2,task=task,source=r["source"],status=r["status"],
                     mode=mode,cue=cue,fmt=fmt,src=src,**scored,ll=ll,mass=answer["mass"],
                     raw=tuple(answer["tokens"]),scores=answer["scores"],digest=data["digest"]))
    assert len(rows)==cfg["questions"]*42
    return cfg,rows,cache,shifts,len(nav)


def slices(s):
    g={"all":s}
    for name in ("task","source","status"):
        g.update({k[0]:z for k,z in group(s,name).items()})
    return g


def interval(s,field,func):
    # Retain the two reciprocal donor images together even if a task is absent from one.
    pairs=list(group(s,"pair").values())
    draws=bootstrap([unit[0]["source"]+"."+unit[0]["status"] for unit in pairs])
    num=np.array([sum(func(t) for t in unit) for unit in pairs])
    denom=np.array([len(unit) for unit in pairs])
    total=num[draws].sum(1)
    mean=field not in ("hit","valid","strict","token")
    value=num.sum()
    if mean:
        total=total/denom[draws].sum(1)
        value=value/denom.sum()
    lo,hi=np.quantile(total,[.025,.975])
    return value,lo,hi


def score(rows):
    idx={(t["i"],t["j"],t["mode"],t["cue"],t["fmt"],t["src"]):t for t in rows}
    assert len(idx)==len(rows)
    outcomes=[]
    comparisons=[]
    cue_effect=[]
    for (mode,cue,fmt,src),all_rows in sorted(group(rows,"mode","cue","fmt","src").items()):
        def find(t,source=src,phrase=cue,path=mode,style=fmt):
            return idx[t["i"],t["j"],path,phrase,"none" if source=="blank" else style,source]
        for scope,s in slices(all_rows).items():
            images=group(s,"i")
            about=dict(mode=mode,cue=cue,fmt=fmt,scope=scope,items=len(images),pairs=len(group(s,"pair")),n=len(s))
            outcomes.append(dict(**about,src=src,complete=sum(all(t["hit"] for t in unit) for unit in images.values()),
               **{k:sum(t[k] for t in s) for k in ("hit","valid","limit","tie","strict","token")},
               **{k:avg(s,k) for k in ("ll","margin","mass")}))
            if src!="own":
                continue
            for ctrl in ("wrong","ref","blank"):
                others=[find(t,ctrl) for t in s]
                shifts=[t["margin"]-w["margin"] for t,w in zip(s,others,strict=True)]
                row=dict(**about,control=ctrl,**{f"diff_{k}":sum(t[k]!=w[k] for t,w in zip(s,others,strict=True))
                     for k in ("digest","raw","resp")},won=sum(t["hit"]>w["hit"] for t,w in zip(s,others,strict=True)),
                     lost=sum(t["hit"]<w["hit"] for t,w in zip(s,others,strict=True)),
                     up=sum(v>0 for v in shifts),down=sum(v<0 for v in shifts),
                     abs_margin=np.mean(np.abs(shifts)),max_letter=max(np.max(np.abs(np.asarray(t["scores"])-w["scores"]))
                                for t,w in zip(s,others,strict=True)))
                for field in ("hit","valid","strict","margin","ll"):
                    v,lo,hi=interval(s,field,lambda t:t[field]-find(t,ctrl)[field])
                    row.update({field:v,field+"_lo":lo,field+"_hi":hi})
                assert row["won"]-row["lost"]==row["hit"]
                comparisons.append(row)
                if cue=="check" and scope in ("all","normal","abnormal"):
                    for field in ("hit","margin","ll","strict"):
                        def benefit(t,k):
                            return find(t,"own",k)[field]-find(t,ctrl,k)[field]
                        a,lo,hi=interval(s,field,lambda t:benefit(t,"check")-benefit(t,"plain"))
                        cue_effect.append(dict(**about,control=ctrl,field=field,delta=a,lo=lo,hi=hi))
    return outcomes,comparisons,cue_effect


def main():
    job=parents()[2]
    cfg,raw,storage,drifts,controls=collect(job)
    scores,pairs,effects=score(raw)
    shifts=[]
    for (cue,fmt,ctrl),s in group(drifts,"cue","fmt","control").items():
        shifts.append(dict(cue=cue,fmt=fmt,control=ctrl,n=len(s),
                 **{k:avg(s,k) for k in ("first","all","late")},
                 low=min(v["all"] for v in s),high=max(v["all"] for v in s)))
    footprints=[]
    for (mode,fmt),s in group(storage,"mode","fmt").items():
        assert all(t["bytes"]==s[0]["bytes"] for t in s)
        footprints.append(dict(mode=mode,fmt=fmt,**{k:s[0][k] for k in ("pre","kept","bytes")}))
    for name,data in dict(answers=scores,pairs=pairs,cues=effects,drift=shifts,footprint=footprints,
                        raw=raw,storage=storage,shifts=drifts).items():
        table(name+".csv",data)
    dump_metrics([metric("NC01","mmad",".".join([z["mode"],z["cue"],z["fmt"],z["src"]]),
                    "hit",z["hit"],"answers","answers.csv") for z in scores if z["scope"]=="all"])
    save("summary.json",dict(job=job,probe=cfg["probe"],items=cfg["items"],questions=cfg["questions"],
                rows=len(raw),distinct_blank_prompts=controls,seed=2481,draws=4096))


if __name__=="__main__":
    main()
