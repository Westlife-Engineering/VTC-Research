"""MY03. Pair ND01b and high-scale counterfactuals on the same physical support."""
from collections import Counter
import csv
from pathlib import Path
import runpy

import numpy as np

from common import expired,parent_file,read_jsonl,save
from identical.grade import aggregate,contrast
from multitask.grade import bootstrap
from reallocateqa.score import TASKS,join as lower
from scalespaceqa.ratio import A
from scalespaceqa.score import match
from scalespaceqa.wide_score import summarize_checks
from scalespaceqa.zoom import ARMS,ENDPOINTS,LAYOUTS,READS,lift
from scorecard import dump_metrics,metric,parents,read,table

N,R,D,Q=ARMS
LOW=("full","mean",*ARMS)
HIGH=("full","mean",*ARMS)
CONTRASTS=(
    ("hot.detail",(N,),(R,)),
    ("cold.detail",(D,),(Q,)),
    ("interaction",(N,Q),(R,D)),
    ("hot.net",(N,),("mean",)),
    ("hot.repeat",(R,),("mean",)),
    ("hot.vs.full",(N,),("full",)),
    ("detail.site",(N,),(D,)),
    ("repeat.site",(R,),(Q,)),
    ("cold.net",(D,),("mean",)),
)


def collect(raw,nd,base,mid,grade):
    h=read(raw)
    assert h["inputs"][2:]==[nd,base,mid,grade]
    assert h["tokens"]==read(base)["tokens"]==read(mid)["tokens"]
    assert h["n"]==92 and h["model"]=="7B" and h["arms"]==list(ARMS)
    lo,model=lower(read(nd)["inputs"])
    assert model=="7B" and len(lo)==92
    new=read_jsonl(parent_file(raw,"density.jsonl"))
    endpoints={r["uid"]:r for r in read_jsonl(parent_file(base,"cases.jsonl"))}
    mean={r["uid"]:r for r in read_jsonl(parent_file(mid,"cases.jsonl"))}
    with parent_file(grade,"pairs.csv").open() as f:
        previous={(r["uid"],r["arm"]):r for r in csv.DictReader(f)}
    checks=[];work=[];rows=[]
    counts=Counter()
    def trace(events):
        for ev in events:
            if ev[0]=="vision":
                counts[f"vision.{ev[1]}"]+=1
            else:
                counts[f"language.b{ev[1]}."+("prefill" if ev[2]>1 else "decode")]+=1
    for i,((d,z,core,u),x) in enumerate(zip(lo,new,strict=True)):
        expired()
        uid=d["uid"]
        assert d["pilot"]==(i<16) and uid==x["uid"] and z==x["design"]
        y,m=endpoints[uid],mean[uid]
        for j,(c,r,t) in enumerate(zip(x["cases"],y["cases"],m["cases"],strict=True)):
            assert c["image"]==r["image"]==t["image"]==d["digests"][j]
            trace(c["events"])
            assert c["meta"]==t["meta"]=={k:v for k,v in r["meta"]["784"].items() if k!="events"}
            assert c["mean"]==t["content"] and c["meta"]["repair"] is None
            assert list(c["arms"])==[*ARMS,*(ENDPOINTS if i in (0,16) else ())]
            for a,b in c["arms"].items():
                trace(b["events"])
                steps=[e for e in b["events"] if e[:2]==["language",2]]
                assert len(steps)==max(len(t["tokens"]) for t in b["answers"])
                assert steps[0][-1]==max(c["meta"]["text"])+len(b["selected"])
                work.append(dict(uid=uid,image=j,arm=a,k=len(b["selected"]),prefill=steps[0][-1],decode=len(steps)-1,
                                 tokens=sum(len(o["tokens"]) for o in b["answers"]),cap=sum(o["stop"]=="cap" for o in b["answers"])))
                if a in ENDPOINTS:
                    ref=(t if a==A else r)["arms"][a]
                    assert b["selected"]==ref["selected"] and b["coords"]==ref["coords"]
                    checks.append(dict(uid=uid,image=j,arm=a,content=int(b["content"]==ref["content"]),
                                       **match(b["answers"],ref["answers"])))
                else:
                    spans=lift(z,a.split(".")[0])
                    assert b["selected"]==[g[0] for g,v in spans] and b["area"]==[len(g) for g,v in spans]
                    assert b["coords"]==x["cases"][0]["arms"][a]["coords"]
            for region in LAYOUTS:
                v,w=(c["arms"][f"{region}.{k}.raw"] for k in READS)
                assert all(v[k]==w[k] for k in ("coords","area","selected"))
        assert u["full"]==contrast(d,y,"full",h["tokens"])
        assert u["mean"]==contrast(d,y,"s392.p392",h["tokens"])
        top=dict(full=contrast(d,y,"full784",h["tokens"]),mean=contrast(d,m,A,h["tokens"]))
        for arm,p in (("full784",top["full"]),(A,top["mean"]),("full",u["full"])):
            assert all(float(previous[uid,arm][k])==v for k,v in p.items())
        top.update({a:contrast(d,x,a,h["tokens"]) for a in ARMS})
        rows.append((d,z,core,{392:{a:u[a] for a in LOW},784:top}))
    assert dict(counts)==h["counts"] and counts["language.b2.prefill"]==len(work)==h["calls"]==748
    assert len(checks)==12
    table("replication.csv",checks)
    table("passes.csv",work)
    table("cost.csv",[dict(arm=a,n=len(g),**{k:sum(t[k] for t in g) for k in ("prefill","decode","tokens","cap")})
        for a in (*ARMS,*ENDPOINTS) for g in [[v for v in work if v["arm"]==a]]])
    return rows,summarize_checks(checks)


def groups(d,z,c):
    return ("all","rest" if not d["pilot"] else "pilot","clean" if z["clean"] else "unclean",
            d["task"],"core" if c else "otherloc" if d["task"]=="loc" else "")


def report(group,rows,baseline):
    labels=[d["task"] if len(rows)<=24 else d["task"]+"/"+d["source"] for d,z,c,m in rows]
    idx=bootstrap(labels)
    info=dict(group=group,n=len(rows),strata=len(set(labels)),singleton=sum(x==1 for x in Counter(labels).values()))
    guided=[];effects=[];paths=[]
    for s in (392,784):
        for a in HIGH:
            values=aggregate([(d,m[s],0) for d,z,c,m in rows],a)
            if s==392 and group!="unclean":
                prior=baseline[group,a]
                assert all(float(prior[k])==x for k,x in values.items() if k in prior)
            guided.append(dict(**info,side=s,arm=a,**values))
    for k in ("evidence","hits","four","sepboth","robust"):
        f=np.mean if k=="evidence" else np.sum
        for name,plus,minus in CONTRASTS:
            contributions={s:np.array([sum(m[s][a][k] for a in plus)-sum(m[s][a][k] for a in minus)
                for d,z,c,m in rows]) for s in (392,784)}
            contributions["784-392"]=contributions[784]-contributions[392]
            for side,t in contributions.items():
                lo,hi=np.percentile(f(t[idx],1),[2.5,97.5])
                effects.append(dict(**info,side=side,contrast=name,measure=k,delta=f(t),lo=lo,hi=hi,
                                    up=(t>0).sum(),down=(t<0).sum(),tie=(t==0).sum()))
        if k in ("four","sepboth"):
            counts=Counter(tuple([m[392]["full"][k]]+[m[784][a][k] for a in HIGH]) for d,z,c,m in rows)
            for keys,count in sorted(counts.items()):
                paths.append(dict(group=group,measure=k,n=count,**dict(zip(("full392","full784","mean784",
                    "hot","repeat","cold","cold_repeat"),keys,strict=True))))
        # Pair the 196-row 784 variants with full 392 and the corresponding 49-row rule.
        for arm,ref in ((N,"full"),(R,"full"),(N,N),("mean","mean")):
            t=np.array([m[784][arm][k]-m[392][ref][k] for d,z,c,m in rows])
            lo,hi=np.percentile(f(t[idx],1),[2.5,97.5])
            effects.append(dict(**info,side="direct",contrast=arm+"-"+ref,measure=k,delta=f(t),lo=lo,hi=hi,
                                up=(t>0).sum(),down=(t<0).sum(),tie=(t==0).sum()))
    return guided,effects,paths


def main():
    job,nd,base,mid,grade=parents()[:5]
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_scalespaceqa.py"))
    for name in ("test_spans","test_ratio","test_lift"):
        tests[name]()
    rows,replay=collect(job,nd,base,mid,grade)
    with parent_file(nd,"guided.csv").open() as f:
        baseline={(r["group"],r["arm"]):r for r in csv.DictReader(f)}
    table("pairs.csv",[dict(uid=d["uid"],task=d["task"],pilot=d["pilot"],source=d["source"],category=d["category"],
        clean=z["clean"],core=c,side=s,arm=a,**m[s][a]) for d,z,c,m in rows for s in (392,784) for a in HIGH])
    guided=[];effects=[];paths=[]
    for group in ("all","rest","pilot","core","otherloc","clean","unclean",*TASKS):
        expired()
        sub=[row for row in rows if group in groups(*row[:3])]
        g,e,p=report(group,sub,baseline)
        guided+=g
        effects+=e
        paths+=p
    table("guided.csv",guided)
    table("effects.csv",effects)
    table("trajectories.csv",paths)
    # Conditioned intersections are diagnostics, never estimates of added value.
    shared=[]
    for group in ("all","rest","loc","class"):
        for k in ("four","sepboth"):
            for f,g in ((0,0),(0,1),(1,0),(1,1)):
                sub=[m for d,z,c,m in rows if group in groups(d,z,c) and
                     m[392]["full"][k]==f and m[784]["full"][k]==g]
                if sub:
                    shared.append(dict(group=group,measure=k,full392=f,full784=g,n=len(sub),
                        low_mean=sum(m[392]["mean"][k] for m in sub),low_hot=sum(m[392][N][k] for m in sub),
                        mean=sum(m[784]["mean"][k] for m in sub),hot=sum(m[784][N][k] for m in sub),
                        repeat=sum(m[784][R][k] for m in sub),cold=sum(m[784][D][k] for m in sub),
                        cold_repeat=sum(m[784][Q][k] for m in sub),
                        rescued=sum(m[784][N][k] and not m[784]["mean"][k] for m in sub),
                        lost=sum(not m[784][N][k] and m[784]["mean"][k] for m in sub),
                        strict_rescue=sum(m[784][N][k] and not any(m[784][a][k] for a in ("mean",R,D,Q)) for m in sub)))
    table("retention.csv",shared)
    dump_metrics([metric("mmad.my03."+r["group"],"mmad",str(r["side"])+"."+r["arm"],k,r[k],
                        dict(evidence="logit",hits="answers").get(k,"pairs"),"guided.csv")
                  for r in guided for k in ("hits","four","sepboth","evidence")])
    save("summary.json",dict(inputs=parents(),n=len(rows),model="7B",tests=True,seed=2481,
        bootstrap=4096,counts=read(job)["counts"],replay=replay,nd=True,matched=True))


if __name__=="__main__":
    main()
