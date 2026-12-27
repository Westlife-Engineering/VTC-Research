"""MN01. Check paired replay against MF01 and estimate per-question stage effects."""
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from multitask.grade import ALL,bootstrap,collect,item
from multitask.panel import panel
from scorecard import dump_metrics,metric,parents,read,table
from stageqa.stages import CUTS

EDITS = tuple("b"+str(k) for k in CUTS)
ARMS = ("full","mean",*EDITS)


def checked(inputs):
    base = read(inputs[0])
    data,model = collect(base["inputs"])
    original = {r["id"]:(r,d,q) for r,d,q in data}
    answers = []
    known = set()
    for rid in inputs[1:]:
        h = read(rid)
        assert h["model"]==model and h["full"]==[7,15,23,31] and tuple(h["cuts"])==CUTS
        assert all(h["tokens"]==read(run)["tokens"] and h["panel"]==read(run)["panel"] for run in base["inputs"])
        jobs = panel(h["panel"],h["part"],h["src"])
        records = read_jsonl(parent_file(rid,"stage.jsonl"))
        assert len(jobs)==len(records)==h["n"] and h["calls"]==len(jobs)*len(ARMS)
        for r,d in zip(jobs,records,strict=True):
            ref,orig,qs = original[d["id"]]
            assert ref==r and d["id"] not in known
            known.add(d["id"])
            assert all(d[k]==orig[k] for k in ("questions","template","image"))
            assert tuple(d["arms"])==ARMS and set(d["geometry"])==set(EDITS)
            for name in ("full","mean"):
                assert d["arms"][name]==orig["arms"][name]
            for key,arm in d["arms"].items():
                if key in EDITS:
                    assert arm["selected"]==orig["arms"]["mean"]["selected"]
                assert len(arm["answers"])==len(qs)
            obs = []
            for i,(q,(task,_)) in enumerate(zip(r["questions"],qs,strict=True)):
                obs.append((task,{k:item(q,a["answers"][i],h["tokens"]) for k,a in d["arms"].items()}))
            answers.append((r,d,obs))
    return answers,model


def summary(examples,label,model):
    out = []
    imgs = {r["id"]:r["source"] for r,v in examples}
    ix = {k:i for i,k in enumerate(imgs)}
    ids = [ix[r["id"]] for r,v in examples]
    boot = bootstrap(list(imgs.values()))
    total = np.bincount(ids)[boot].sum(1)
    for arm in ARMS:
        m = [v[arm] for r,v in examples]
        b = [v["mean"] for r,v in examples]
        f = [v["full"] for r,v in examples]
        ok = np.array([v["hit"] for v in m])
        full = np.array([v["hit"] for v in f])
        ref = np.array([v["hit"] for v in b])
        d = np.array([x["margin"]-y["margin"] for x,y in zip(m,b,strict=True)])
        row = dict(model=model,group=label,arm=arm,images=len(imgs),n=len(m),correct=ok.sum(),
                   valid=sum(x["valid"] for x in m),changed=sum(x["resp"]!=y["resp"] for x,y in zip(m,b)),
                   changed_full=sum(x["resp"]!=y["resp"] for x,y in zip(m,f)),gain=(ok>ref).sum(),
                   loss=(ok<ref).sum(),full_gain=(ok>full).sum(),full_loss=(ok<full).sum(),
                   margin=np.mean([x["margin"] for x in m]),abs_shift=np.abs(d).mean())
        for name,x in (("delta",ok-ref),("shift",d)):
            lo,hi = np.percentile(np.bincount(ids,weights=x)[boot].sum(1)/total,[2.5,97.5])
            row[name],row[name+"_lo"],row[name+"_hi"] = x.mean(),lo,hi
        out.append(row)
    return out


def main():
    inputs = parents()[:int(sys.argv[1])]
    data,model = checked(inputs)
    tasks,geo,metrics = [],[],[]
    for group in ("all","abnormal","normal",*ALL):
        expired()
        examples = [(r,v) for r,d,q in data for t,v in q if group in ("all",r["status"],t)]
        if examples:
            tasks.extend(summary(examples,group,model))
    for key in EDITS:
        g = [d["geometry"][key] for r,d,q in data]
        row = dict(model=model,arm=key,n=len(g),overflow=sum(key in d["precision"] for r,d,q in data))
        for k in g[0]:
            vals = np.array([u[k] for u in g])
            row[k],row[k+"_lo"],row[k+"_hi"] = vals.mean(),vals.min(),vals.max()
        geo.append(row)
    for r in tasks:
        if r["group"] in ("all","abnormal","normal"):
            metrics.append(metric("mmad.stage."+r["group"],"mmad",model+"."+r["arm"],
                                  "correct",r["correct"],"count","stages.csv"))
    table("geometry.csv",geo)
    table("stages.csv",tasks)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=inputs,model=model,n=len(data),questions=sum(len(q) for r,d,q in data),
                             controls=len(data)*2,unit="image",seed=2481,bootstrap=4096))


if __name__=="__main__":
    main()
