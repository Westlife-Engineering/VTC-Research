"""NN02. Validate the frozen scope, recover per-image features and paired endpoints."""
import csv
import numpy as np

from common import parent_file,sha
from identical.count import split
from identical.grade import contrast
from multitask.grade import TASK,item
from multitask.vqa import ABC
from reallocateqa.multiread import locations,pieces
from scorecard import read

from askbudget.overlap import gather,union,components
from askbudget.layout import TASKS,stats,gap


def evidence(q,r):
    assert len(q["options"])==4
    return gap(r["scores"][:4],ABC.index(q["answer"]))


def recover(ids):
    mu,scope,test=ids[:3]
    deps=read(scope)["inputs"]
    assert deps[0]==mu and read(test)["tests"]==11
    tr,models,jobs,info,examples=gather(deps)
    data=read(scope,"links.json")
    sides=data["matched"]
    forbidden=union(sides[r["sha256"]] for d,rs in jobs for r in rs)
    mask=np.array([r["status"]=="abnormal" and not union([sides[r["sha256"]]])&forbidden for r in tr])
    assert [r["sha256"] for r,i in zip(tr,mask) if i]==data["mf"]
    test_jobs=[(d,rs,x) for (d,rs),x in zip(jobs,examples,strict=True) if d["task"] in TASKS]
    assert [d["uid"] for d,rs,x in test_jobs]==data["mu"]
    groups=components([union(sides[r["sha256"]] for r in rs) for d,rs,x in test_jobs])
    assert groups==data["cluster"]
    assert len(set(groups))==81 and mask.sum()==73 and len(test_jobs)==92
    bytask={k:[] for k in TASKS}
    for r,i in zip(tr,mask):
        if i:
            for q in r["questions"]:
                if TASK[q["task"]] in TASKS:
                    bytask[TASK[q["task"]]].append((r["source"],r["category"],q["prompt"],*split(q)[:2]))
    overlap=[]
    for k in TASKS:
        answers=bytask[k]
        rows=[d for d,rs,x in test_jobs if d["task"]==k]
        n=np.zeros(4,int)
        for d in rows:
            q=d["views"][0]
            stem=split(dict(**q,answer=q["targets"][0]))[0]
            n+=[any((s,c)==(d["source"],d["category"]) for s,c,p,h,u in answers),
                any(h==stem for s,c,p,h,u in answers),
                any(h==stem and sorted(u)==sorted(q["options"]) for s,c,p,h,u in answers),
                any(p==v["prompt"] for s,c,p,h,u in answers for v in d["views"])]
        overlap.append(dict(task=k,pairs=len(rows),category=n[0],stem=n[1],menu=n[2],exact=n[3]))
    train={}
    for m,raw in models:
        rows=[]
        for r,z,keep in zip(tr,raw,mask,strict=True):
            if not keep:
                continue
            p=locations(z["values"])["own"]
            assert p==z["design"]["own"]
            sel=[g[0] for g,b in pieces(p,"hot")]
            keys=["mean","own.detail","own.repeat","normal","own.normal"]
            assert all(z["arms"][k]["selected"]==sel for k in keys if k.startswith("own."))
            feat=stats(z["values"],p)
            for task in TASKS:
                i,=[i for i,q in enumerate(r["questions"]) if TASK[q["task"]]==task]
                q=r["questions"][i]
                a,b,c,d,e=[z["arms"][k]["answers"][i] for k in keys]
                g,h,j,l,n=[evidence(q,o) for o in (a,b,c,d,e)]
                rows.append(dict(x=feat,task=task,source=r["source"],gain=h-g,detail=h-j,
                                 absolute=abs(h-g),normal=n-l,hit=item(q,b,m["tokens"])["hit"]-item(q,a,m["tokens"])["hit"]))
        train[m["model"]]={k:np.asarray([u[k] for u in rows]) for k in rows[0]}
    target=[]
    for (d,rs,x),label in zip(test_jobs,groups,strict=True):
        for i,u in enumerate(x["cases"]):
            p=locations(u["dist"])["own"]
            assert p==u["plans"]["anomaly"]
            for v,k in ((p,"anomaly.own"),(x["cases"][1-i]["plans"]["anomaly"],"anomaly.switch")):
                assert u["arms"][k]["selected"]==[g[0] for g,b in pieces(v,"hot")]
            target.append(dict(x=stats(u["dist"],p),group=d["source"]+"/"+d["task"],source=d["source"],
                          task=d["task"],cluster=label,tie=sha(("NN02/"+u["image"]).encode())))
    target={k:np.asarray([a[k] for a in target]) for k in target[0]}
    assert len(set(target["tie"]))==184
    return train,target,overlap,(test_jobs,info["tokens"],deps[2])


ARMS=("mean","anomaly.own","anomaly.switch")


def grade(batch):
    jobs,tokens,original=batch
    result=[]
    for d,rs,x in jobs:
        for i,u in enumerate(x["cases"]):
            data={k:[] for k in ("gap","hit","tokens","d","valid")}
            for arm in ARMS:
                a=[]
                for v,r in zip(d["views"],u["arms"][arm]["answers"],strict=True):
                    q=dict(options=v["options"],answer=v["targets"][i])
                    res=item(q,r,tokens)
                    dx=[r["scores"][ABC.index(n)] for n in v["targets"]]
                    a.append(dict(gap=evidence(q,r),hit=res["hit"],valid=res["valid"],
                                  tokens=len(r["tokens"]),d=dx[i]-dx[1-i]))
                for k in data:
                    data[k].append([f[k] for f in a])
            result.append(data)
    out={k:np.asarray([r[k] for r in result]) for k in result[0]}
    with parent_file(original,"read.csv").open() as f:
        prior={r["arm"]:r for r in csv.DictReader(f) if r["group"]=="abnormal"}
    for j,k in enumerate(ARMS):
        for t,(d,rs,x) in enumerate(jobs):
            score=contrast(d,x,k,tokens)
            idx=slice(2*t,2*t+2)
            assert out["hit"][idx,j].sum()==score["hits"] and out["d"][idx,j].mean()==score["evidence"]
        assert int(prior[k]["hits"])==out["hit"][:,j].sum()
        assert int(prior[k]["four"])==out["hit"][:,j].reshape(-1,4).all(1).sum()
        assert abs(float(prior[k]["evidence"])-out["d"][:,j].mean())<1.e-12
    return out
