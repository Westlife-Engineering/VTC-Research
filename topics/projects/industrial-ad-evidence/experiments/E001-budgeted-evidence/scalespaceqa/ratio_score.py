"""MY02. Distinguish width, compression factor and coordinate spacing."""
from collections import Counter
import csv
from pathlib import Path
import runpy

import numpy as np
from common import expired,parent_file,read_jsonl,save
from identical.freeze import LIMIT
from identical.grade import aggregate,contrast
from multitask.grade import bootstrap
from scalespaceqa.grid import WIDE
from scalespaceqa.ratio import A,B,PLANS,REPLAY
from scalespaceqa.score import collect,match
from scalespaceqa.wide_score import S,M,H,F,G,T,levels,summarize_checks
from scorecard import dump_metrics,metric,parents,read,table

ARMS=(*WIDE,A,B)
# Each difference-of-differences subtracts the last pair from the first.
CMP=(("ratio",A,G),("ratio",M,F),("matched_factor",A,G,M,F),
     ("more_rows",A,H),("native_width",A,F),("matched_span",B,F),
     ("span",A,B),("scale",A,M),("native",G,F),("matched_length49",H,M),
     ("matched_span49",T,S),("compact",B,G),("compact_rows",B,H))


def join(job,base,score):
    h=read(job)
    g=read(base)
    assert h["plans"]==PLANS and h["inputs"][2:]==[base,score] and h["model"]=="7B"
    assert h["tokens"]==g["tokens"] and h["panel"]==g["panel"] and h["cap"]==g["cap"]==8
    old,replication,_=collect(base,WIDE)
    assert summarize_checks(replication)==read(score)["prior"]
    cases=read_jsonl(parent_file(job,"cases.jsonl"))
    legacy=read_jsonl(parent_file(base,"cases.jsonl"))
    assert h["n"]==len(cases)==len(legacy)==len(old)==129
    counts=Counter()
    checks=[];cost=[];same=[]
    def trace(events):
        for ev in events:
            if ev[0]=="vision":
                counts[f"vision.{ev[1]}"]+=1
            else:
                counts[f"language.b{ev[1]}."+("prefill" if ev[2]>1 else "decode")]+=1
    for i,((d,m,_),x,y) in enumerate(zip(old,cases,legacy,strict=True)):
        assert d["uid"]==x["uid"]==y["uid"]
        anchor=i in (0,24)
        for j,(r,s) in enumerate(zip(x["cases"],y["cases"],strict=True)):
            assert r["image"]==s["image"]==d["digests"][j]
            trace(r["events"])
            ref=s["meta"]["784"]
            assert r["compact"]==s["meta"]["392"]["positions"]==s["arms"][F]["coords"]
            assert r["meta"]=={k:v for k,v in ref.items() if k!="events"}
            assert r["meta"]["repair"] is None
            same.append(dict(uid=d["uid"],image=j,compact=True,visual=True,pixels=True,pooled49=True))
            arms=r["arms"]
            assert list(arms)==[*PLANS,*(REPLAY if anchor else {})]
            assert arms[B]["coords"]==r["compact"] and arms[A]["coords"]!=r["compact"]
            assert arms[A]["selected"]==[28*a+b for a in range(0,28,2) for b in range(0,28,2)]
            assert arms[B]["selected"]==list(range(196))
            assert r["content"]==arms[A]["content"]==arms[B]["content"]
            for a,v in arms.items():
                trace(v["events"])
                b=[e for e in v["events"] if e[:2]==["language",2]]
                assert len(b)==max(len(t["tokens"]) for t in v["answers"])
                assert len(v["answers"])==2 and b[0][-1]==max(ref["text"])+len(v["selected"])
                cost.append(dict(uid=d["uid"],image=j,pilot=d["pilot"],arm=a,replay=a in REPLAY,
                    k=len(v["selected"]),prefill=b[0][-1],decode=len(b)-1,
                    tokens=sum(len(o["tokens"]) for o in v["answers"]),cap=sum(o["stop"]=="cap" for o in v["answers"])))
                if a in REPLAY:
                    w=s["arms"][a]
                    assert v["coords"]==w["coords"] and v["selected"]==w["selected"]
                    checks.append(dict(uid=d["uid"],image=j,arm=a,content=int(v["content"]==w["content"]),
                                       **match(v["answers"],w["answers"])))
        for a in PLANS:
            m[a]=contrast(d,x,a,h["tokens"])
    assert dict(counts)==h["counts"] and counts["language.b2.prefill"]==len(cost)==h["calls"]==528
    assert len(checks)==12 and len(same)==258
    table("replication.csv",checks)
    table("content.csv",same)
    table("passes.csv",cost)
    table("cost.csv",[dict(arm=a,n=len(grp),**{k:sum(w[k] for w in grp) for k in ("prefill","decode","tokens","cap")})
                       for a in (*PLANS,*REPLAY) for grp in [[t for t in cost if t["arm"]==a]]])
    return old,summarize_checks(checks)


def grade(part,task,group):
    labels=[d["task"]+"/"+d["source"] for d,m,z in group]
    ix=bootstrap(labels)
    info=dict(part=part,task=task,n=len(group),strata=len(set(labels)),
              singleton=sum(n==1 for n in Counter(labels).values()))
    rows=[dict(**info,arm=a,**aggregate(group,a),**levels([m[a] for d,m,z in group])) for a in ARMS]
    effects=[]
    for k in ("evidence","weak","bias","order_shift","hits","sepboth","robust","four","both","other"):
        data={a:np.array([m[a][k] for d,m,z in group],float) for a in ARMS}
        reducer=np.mean if k in ("evidence","weak","bias","order_shift") else np.sum
        for kind,a,b,*other in CMP:
            diff=data[a]-data[b]
            if other:
                diff-=data[other[0]]-data[other[1]]
            lo,hi=np.quantile(reducer(diff[ix],axis=1),[.025,.975])
            effects.append(dict(**info,kind=kind,arm=a,ref=b,subtract=" ".join(other),measure=k,
                delta=reducer(diff),lo=lo,hi=hi,up=int((diff>1e-12).sum()),down=int((diff< -1e-12).sum()),
                zero=int((np.abs(diff)<=1e-12).sum())))
    return rows,effects


def main():
    job,base,score=parents()[:3]
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_scalespaceqa.py"))
    tests["test_spans"]()
    tests["test_ratio"]()
    jobs,replay=join(job,base,score)
    table("pairs.csv",[dict(uid=d["uid"],task=d["task"],source=d["source"],category=d["category"],
        pilot=d["pilot"],original=d["same_order"],arm=a,**m[a]) for d,m,z in jobs for a in ARMS])
    prev={(r["part"],r["task"],r["arm"]):r for r in csv.DictReader(parent_file(score,"reading.csv").open())}
    rows=[];effects=[];metrics=[];slices=[];paths=[]
    for part in ("rest","all","pilot"):
        sub=[v for v in jobs if part=="all" or v[0]["pilot"]==(part=="pilot")]
        assert len(sub)==dict(rest=105,all=129,pilot=24)[part]
        for task in ("all",*LIMIT):
            expired()
            g=[v for v in sub if task in ("all",v[0]["task"])]
            if not g:
                continue
            # Count recovered and newly introduced successes separately.
            for a in PLANS:
                for measure in ("four","sepboth","robust"):
                    n=Counter(tuple(m[arm][measure] for arm in (F,G,a,H)) for d,m,z in g)
                    paths.extend(dict(part=part,task=task,arm=a,measure=measure,full392=f,full784=u,
                        to196=v,to49=w,n=count) for (f,u,v,w),count in sorted(n.items()))
            rr,ee=grade(part,task,g)
            rows+=rr
            effects+=ee
            for src in sorted(set(d["source"] for d,b,z in g)):
                s=[v for v in g if v[0]["source"]==src]
                for arm in ARMS:
                    slices.append(dict(part=part,task=task,source=src,n=len(s),arm=arm,**aggregate(s,arm)))
    for r in rows:
        for k in ("sepboth","robust","four","evidence","hits"):
            if r["arm"] in WIDE:
                assert r[k]==float(prev[(r["part"],r["task"],r["arm"])][k])
            metrics.append(metric("mmad.my02."+r["part"]+"."+r["task"],"mmad",r["arm"],k,
                                  r[k],dict(evidence="logit",hits="answers").get(k,"pairs"),"reading.csv"))
    table("reading.csv",rows)
    table("effects.csv",effects)
    table("sources.csv",slices)
    table("trajectories.csv",paths)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents(),n=len(jobs),model="7B",tests=True,seed=2481,
        bootstrap=4096,strata="task/source",counts=read(job)["counts"],replay=replay,previous=len(prev)))


if __name__=="__main__":
    main()
