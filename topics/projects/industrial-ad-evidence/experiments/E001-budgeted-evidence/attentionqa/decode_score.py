"""MQ02. Compare generated decisions, response margins and joint effects by image."""
import sys

import numpy as np

from attentionqa.decode import ARMS
from common import expired,parent_file,read_jsonl,save
from multitask.grade import ALL,bootstrap,collect,item
from multitask.panel import panel
from multitask.release import SOURCES
from scorecard import dump_metrics,metric,parents,read,table


def join(inputs):
    baseline,raw,mq = inputs
    original,model = collect(read(baseline)["inputs"])
    prev = {r["id"]:(r,d,q) for r,d,q in original}
    h = read(raw)
    assert read(mq)["model"]==h["model"]==model and h["restored"] and h["cap"]==8
    assert h["arms"]==list(ARMS) and h["side"]==392
    obs = {d["id"]:d for rid in read(mq)["inputs"][1:] for d in read_jsonl(parent_file(rid,"mass.jsonl"))}
    jobs = panel(h["panel"],h["part"],h["src"])
    result = read_jsonl(parent_file(raw,"answers.jsonl"))
    assert len(jobs)==len(result)==h["n"]==len(prev)==144 and len(obs)==96
    checks = {k:[] for k in ARMS}
    data = []
    for r,d in zip(jobs,result,strict=True):
        expired()
        row,b,out = prev.pop(r["id"])
        assert row==r
        assert all(d[k]==b[k] for k in ("id","template","questions","image","visual"))
        z = obs.pop(r["id"]) if r["status"]=="abnormal" else None
        if z:
            assert all(d[k]==z[k] for k in ("id","template","questions","image"))
        for a in ARMS:
            arm = d["arms"][a]
            if a in ("mean","full"):
                assert arm==b["arms"][a]
            else:
                assert all(arm[k]==b["arms"]["mean"][k] for k in ("content","selected"))
                assert len(d["calls"][a])==max(len(u["tokens"]) for u in arm["answers"])
            assert len(arm["answers"])==len(out)
            if z:
                m = z["query"][a]
                assert all(m[k]==arm[k] for k in ("content","selected"))
                for u,v,t in zip(arm["answers"],m["pair"],m["top"],strict=True):
                    checks[a].append((np.max(np.abs(np.asarray(u["scores"])-v)),int(t==u["tokens"][0])))
        q = []
        for i,(v,(task,_)) in enumerate(zip(r["questions"],out,strict=True)):
            q.append((task,{k:item(v,d["arms"][k]["answers"][i],h["tokens"]) for k in ARMS}))
        assert len(q)==len(out)
        data.append((r,q))
    assert not prev and not obs
    audit = []
    for k,v in checks.items():
        err,hit = np.array(v).T
        audit.append(dict(model=model,arm=k,questions=len(v),maxpair=err.max(),
                          exact=(err==0).sum(),same_top=int(hit.sum())))
    return data,model,audit


def value(x,a):
    return np.array([v[a]["hit"] for v in x],bool)


def fold(rq,model,src,task,a):
    seq = [q for r,q in rq]
    groups = [r["source"]+"/"+r["status"] for r,q in rq]
    x = [v for q in seq for v in q]
    h,g,f = [value(x,b) for b in (a,"mean","full")]
    idx = bootstrap(groups)
    dif = np.asarray([sum(t[a]["hit"]-t["mean"]["hit"] for t in q) for q in seq])
    lo,hi = np.percentile(dif[idx].sum(1),[2.5,97.5])
    delta = np.asarray([u[a]["margin"]-u["mean"]["margin"] for u in x])
    return dict(model=model,source=src,task=task,arm=a,images=len(seq),n=len(x),
                correct=h.sum(),gain=(h&~g).sum(),loss=(~h&g).sum(),net=int(h.sum())-int(g.sum()),
                low=lo,high=hi,changed=sum(u[a]["resp"]!=u["mean"]["resp"] for u in x),
                restore=(h&~g&f).sum(),introduced=(~h&g&f).sum(),
                same_full=sum(u[a]["resp"]==u["full"]["resp"] for u in x),
                margin=np.mean([u[a]["margin"] for u in x]),delta=delta.mean(),higher=(delta>0).sum(),
                lower=(delta<0).sum(),strict_diff=sum(u[a]["strict"]!=u[a]["hit"] for u in x),
                **{k:sum(u[a][k] for u in x) for k in ("strict","token","tie","valid","limit")})


def paired_ad(data,model):
    rows = []
    up = [v for r,q in data for t,v in q if t=="ad.bad"]
    down = [v for r,q in data for t,v in q if t=="ad.good"]
    assert (len(up),len(down))==(96,48)
    for a in ARMS:
        u = value(up,a)
        v = value(down,a)
        s = [np.asarray([z[a]["margin"] for z in side]) for side in (up,down)]
        cmp = s[0][:,None]+s[1][None,:]
        rows.append(dict(model=model,arm=a,abnormal=len(u),normal=len(v),tp=u.sum(),tn=v.sum(),
                         invalid=sum(1-z[a]["valid"] for z in up+down),
                         balanced=(u.mean()+v.mean())/2,rank=(cmp>0).mean()+.5*(cmp==0).mean(),
                         bad_margin=s[0].mean(),good_margin=s[1].mean()))
    return rows


def main():
    inputs = parents()[:int(sys.argv[1])]
    data,model,audit = join(inputs)
    tasks,joint,metrics = [],[],[]
    for src in ("all",*SOURCES):
        expired()
        jobs = [(r,q) for r,q in data if src=="all" or r["source"]==src]
        for task in ("all",*ALL):
            rq = [(r,[v for k,v in q if k==task or task=="all"]) for r,q in jobs
                  if task=="all" or any(k==task for k,v in q)]
            if not rq:
                continue
            for a in ARMS:
                m = fold(rq,model,src,task,a)
                tasks.append(m)
                if src=="all":
                    metrics.append(metric("mmad.readmass."+task,"mmad",model+"."+a,
                                          "correct",m["correct"],"count","generated.csv"))
        for status in ("abnormal","normal"):
            qs = [[v for k,v in q] for r,q in jobs if r["status"]==status]
            for a in ARMS:
                diff = [value(x,a).astype(int)-value(x,"mean") for x in qs]
                joint.append(dict(model=model,source=src,status=status,arm=a,images=len(qs),
                                  allright=sum(int(value(x,a).all()) for x in qs),
                                  better=sum(int(d.sum()>0) for d in diff),worse=sum(int(d.sum()<0) for d in diff),
                                  clash=sum(int(d.min()<0<d.max()) for d in diff),
                                  stable=sum(int(not d.any()) for d in diff)))
    table("generated.csv",tasks)
    table("together.csv",joint)
    table("decision.csv",paired_ad(data,model))
    table("equal.csv",audit)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=inputs,model=model,n=len(data),bootstrap=4096,seed=2481))


if __name__=="__main__":
    main()
