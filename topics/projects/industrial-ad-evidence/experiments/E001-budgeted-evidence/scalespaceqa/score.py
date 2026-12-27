"""MY01. Score MU01 contrasts and decompose content scale vs assigned span."""
from collections import Counter
from pathlib import Path
import runpy

import numpy as np
import torch

from common import parent_file,read_jsonl,save
from identical.freeze import restore,LIMIT
from identical.grade import aggregate,contrast
from multitask.grade import bootstrap
from scalespaceqa.grid import blocks,PLANS,SIDES
from scorecard import dump_metrics,metric,parents,read,table


def match(a,b):
    diff=np.abs(np.asarray([x["scores"] for x in a])-np.asarray([x["scores"] for x in b]))
    return dict(exact_scores=int((diff==0).all(-1).sum()),max_abs=float(diff.max()),
                exact_tokens=sum(x["tokens"]==y["tokens"] for x,y in zip(a,b,strict=True)),
                exact_text=sum(x["raw"]==y["raw"] for x,y in zip(a,b,strict=True)),
                exact_records=sum(x==y for x,y in zip(a,b,strict=True)))


def collect(job,plans=PLANS):
    h=read(job)
    panel=h["panel"]
    previous=h["inputs"][2]
    old=read(previous)
    assert h["tokens"]==old["tokens"] and h["model"]==old["model"]=="7B"
    assert h["plans"]=={a:list(z) for a,z in plans.items()}
    assert h["part"] in ("pilot","all") and old["part"]=="pilot" and old["frozen"]==panel
    cases=read_jsonl(parent_file(job,"cases.jsonl"))
    legacy=read_jsonl(parent_file(previous,"cases.jsonl"))
    jobs=restore(panel,h["part"])
    if h["part"]=="all":
        rest=h["inputs"][3]
        r=read(rest)
        assert r["model"]=="7B" and r["part"]=="rest" and r["frozen"]==panel and r["tokens"]==h["tokens"]
        legacy+=read_jsonl(parent_file(rest,"cases.jsonl"))
        jobs=sorted(jobs,key=lambda it:not it[0]["pilot"])
    assert len(jobs)==h["n"]==(24 if h["part"]=="pilot" else 129)
    assert h["calls"]==len(jobs)*2*len(plans)
    checks=[];work=[];items=[]
    forward=Counter()
    def trace(events):
        for call in events:
            if call[0]=="vision":
                forward[f"vision.{call[1]}"]+=1
            else:
                assert call[0]=="language"
                forward[f"language.b{call[1]}."+("prefill" if call[2]>1 else "decode")]+=1
    for (d,_),x,y in zip(jobs,cases,legacy,strict=True):
        assert d["uid"]==x["uid"]==y["uid"]
        assert [c["image"] for c in x["cases"]]==d["digests"]
        repairs=0
        for j,(c,ref) in enumerate(zip(x["cases"],y["cases"],strict=True)):
            assert c["image"]==ref["image"]
            m,z=c["meta"],c["arms"]
            a=m["392"]
            assert all(a[k]==ref[k] for k in ("template","ids","positions"))
            for side in SIDES:
                q=m[str(side)]
                trace(q["events"])
                repairs+=int(q["repair"] is not None)
                assert q["template"]==a["template"] and q["text"]==a["text"]
                assert q["events"][0]==["vision",(side//14)**2]
                assert all(u["meta"][str(side)]["kept_pos"]==q["kept_pos"] for u in x["cases"])
            assert list(z)==list(plans)
            assert len({m[str(side)]["kept_pos"][0] for side in SIDES})==3
            for arm,(s,p) in plans.items():
                r=z[arm]
                trace(r["events"])
                if arm in ("full","full784"):
                    assert r["selected"]==list(range((s//28)**2)) and r["content"]==m[str(s)]["visual"]
                else:
                    assert r["content"]==m[str(s)]["pooled"]
                    assert r["coords"]==m[str(p)]["kept_pos"]
                    assert r["selected"]==blocks(p,"cpu")[:,0].tolist()
                b=[u for u in r["events"] if u[:2]==["language",2]]
                assert len(b)==max(len(ans["tokens"]) for ans in r["answers"])
                assert len(r["answers"])==2 and b[0][-1]==max(a["text"])+len(r["selected"])
                work.append(dict(uid=x["uid"],image=j,arm=arm,side=s,span=p,k=len(r["selected"]),
                      patches=(s//14)**2,projected=(s//28)**2,compose=1 if arm in ("full","full784") else (s//196)**2,
                      text=sum(a["text"]),prefill=b[0][-1],steps=len(b),tokens=sum(len(ans["tokens"]) for ans in r["answers"]),
                      cap=sum(ans["stop"]=="cap" for ans in r["answers"]),repairs=int(m[str(s)]["repair"] is not None)))
            for arm,key in (("full","full"),("s392.p392","mean")):
                p,q=z[arm],ref["arms"][key]
                assert p["selected"]==q["selected"]
                checks.append(dict(uid=x["uid"],image=j,arm=arm,content=int(p["content"]==q["content"]),
                                    repair=int(a["repair"]==ref["repair"]),**match(p["answers"],q["answers"])))
        metrics={a:contrast(d,x,a,h["tokens"]) for a in plans}
        items.append((d,metrics,repairs))
    assert dict(forward)==h["counts"]
    return items,checks,work


def comparisons():
    for a,(s,p) in PLANS.items():
        if a!="full":
            yield "anchor",a,"full"
        if s!=196 and a!="full":
            yield "content",a,f"s196.p{p}"
        if p!=196 and a!="full":
            yield "span",a,f"s{s}.p196"
    yield "native","s392.p392","s196.p196"
    yield "native","s784.p784","s196.p196"
    yield "native","s784.p784","s392.p392"
    for p in SIDES:
        yield "content",f"s784.p{p}",f"s392.p{p}"


def effects(jobs,task):
    # Pilot has 4 pairs/task. Avoid singleton task x source strata for intervals.
    index=bootstrap([d["task"] for d,_,_ in jobs])
    for k in ("evidence","hits","four","sepboth","robust","both","bias","weak"):
        mean=k in ("evidence","bias","weak")
        data={a:np.array([m[a][k] for d,m,z in jobs],float) for a in PLANS}
        def row(kind,arm,ref,diff):
            reduce=np.mean if mean else np.sum
            lo,hi=np.percentile(reduce(diff[index],axis=1),[2.5,97.5])
            return dict(task=task,n=len(jobs),kind=kind,arm=arm,ref=ref,measure=k,delta=reduce(diff),lo=lo,hi=hi,
                        up=(diff>1.e-12).sum(),down=(diff< -1.e-12).sum())
        for kind,a,b in comparisons():
            yield row(kind,a,b,data[a]-data[b])
        # Decompose the diagonal change by averaging both possible orders.
        for s,t in ((196,392),(196,784),(392,784)):
            x,y,z,w=[data[f"s{i}.p{j}"] for i,j in ((s,s),(s,t),(t,s),(t,t))]
            content=.5*((z-x)+(w-y))
            coord=.5*((y-x)+(w-z))
            np.testing.assert_allclose(content+coord,w-x,atol=1.e-10)
            for kind,d in (("swap_content",content),("swap_span",coord),("interaction",w-y-z+x)):
                yield row(kind,str(t),str(s),d)


def main():
    path=Path(__file__).resolve().parents[1]/"tests/test_scalespaceqa.py"
    runpy.run_path(str(path))["test_spans"]()
    jobs,checks,work=collect(parents()[0])
    assert len(checks)==96 and len(work)==480
    table("replication.csv",checks)
    table("passes.csv",work)
    table("pairs.csv",[dict(uid=d["uid"],task=d["task"],source=d["source"],category=d["category"],
                          original=d["same_order"],arm=a,**m[a]) for d,m,z in jobs for a in PLANS])
    reading=[];delta=[];metrics=[];counts=[]
    for task in ("all",*LIMIT):
        group=[v for v in jobs if task in ("all",v[0]["task"])]
        assert len(group)==(24 if task=="all" else 4)
        for a in PLANS:
            r=dict(task=task,arm=a,n=len(group),**aggregate(group,a))
            reading.append(r)
            for k in ("evidence","sepboth","four"):
                metrics.append(metric("mmad.my01."+task,"mmad",a,k,r[k],"logit" if k=="evidence" else "pairs","reading.csv"))
        delta+=list(effects(group,task))
    for a in PLANS:
        entries=[x for x in work if x["arm"]==a]
        row={k:entries[0][k] for k in ("arm","side","span","k","patches","projected","compose")}
        row.update(n=len(entries),prefills=len(entries),decodes=sum(x["steps"]-1 for x in entries))
        for k in ("text","prefill","tokens","cap","repairs"):
            row[k]=sum(x[k] for x in entries)
        counts.append(row)
    table("reading.csv",reading)
    table("effects.csv",delta)
    table("cost.csv",counts)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),n=len(jobs),tests=True,seed=2481,bootstrap=4096,strata="task",
        pairs_exact_order=sum(d["same_order"] for d,m,z in jobs),repairs=sum(z for d,m,z in jobs),
        controls=len(checks)*2,content_exact=sum(r["content"] for r in checks),
        scores_exact=sum(r["exact_scores"] for r in checks),tokens_exact=sum(r["exact_tokens"] for r in checks),
        records_exact=sum(r["exact_records"] for r in checks),max_abs=max(r["max_abs"] for r in checks)))


if __name__=="__main__":
    main()
