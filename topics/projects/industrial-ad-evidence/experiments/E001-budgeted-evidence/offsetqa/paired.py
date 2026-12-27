"""NB02. Identical shift on each side leaves difference invariant but changes rank and joint decisions."""
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from identical.freeze import LIMIT,restore
from identical.grade import collect,contrast
from multitask.grade import bootstrap
from multitask.vqa import ABC
from offsetqa.shared import CONTROL
from scorecard import dump_metrics,metric,parents,read,table

ARMS = ("full","mean","mean2","post")
RULES = (("direct",0.),)+tuple((k,b) for k in CONTROL for b in (.5,1.))


def evaluate(scores,goal):
    # Order x image x candidate. The candidate ordering is identical across images.
    v = np.asarray(scores)
    t = np.asarray(goal)
    i,j = np.indices(t.shape)
    assert v.shape[:2]==t.shape==(2,2) and (t[:,0]!=t[:,1]).all()
    gold = v[i,j,t]
    other = v[i,j,t[:,::-1]]
    mask = np.arange(v.shape[-1])[None,None,:]!=t[:,:,None]
    margin = gold-np.where(mask,v,-np.inf).max(2)
    success = margin>0
    relative = gold-other
    offset = np.abs(relative[:,0]-relative[:,1])*.5
    delta = relative.mean(1)
    return dict(correct=success.sum(),both=success.all(1).sum(),four=int(success.all()),
                sepboth=int(delta.min()>0),two=int(relative.min()>0),ties=(margin==0).sum(),
                forced=relative.min(),bias=offset.mean(),response=delta.mean(),margin=margin.mean()),delta


def summarize(d,q,offset):
    n = len(d["views"][0]["options"])
    goal = [[ABC.index(x) for x in v["targets"]] for v in d["views"]]
    a = np.array([[x["arms"][q[0]]["answers"][j]["scores"][:n] for x in q[1]["cases"]] for j in range(2)])
    baseline,y = evaluate(a,goal)
    values = {}
    for key,scale in RULES:
        if scale:
            u = np.array(offset["arms"][key]["scores"])[:,:n]
            z,v = evaluate(a-scale*u[:,None,:],goal)
            assert np.array_equal(y,v)
        else:
            z = baseline
        values[key,scale] = z
    return values


def join(ids):
    main,run = ids
    raw = read(main)["inputs"]
    data,model = collect(raw)
    original = {x["uid"]:x for rid in raw for x in read_jsonl(parent_file(rid,"cases.jsonl"))}
    base = {d["uid"]:by for d,by,stats in data}
    h = read(run)
    assert h["model"]==model and h["calls"]==len(CONTROL)*len(data)
    obs = read_jsonl(parent_file(run,"offsets.jsonl"))
    assert len(obs)==len(original)==h["n"]
    groups = []
    for (d,rows),a in zip(restore(h["frozen"]),obs,strict=True):
        assert d["uid"]==a["uid"]
        x = original.pop(a["uid"])
        assert all(z["template"]==a["templates"] for z in x["cases"])
        assert [a["arms"][k]["k"] for k in CONTROL]==[0,0,196,49]
        arms = {u:summarize(d,(u,x),a) for u in ARMS}
        for u,r in arms.items():
            z = r["direct",0.]
            b = base[d["uid"]][u]
            assert z["correct"]==b["strict"] and z["sepboth"]==b["sepboth"]
            assert z["two"]==b["robust"] and z["response"]==b["evidence"]
        groups.append((d,arms))
    return groups,model


def main():
    ids = parents()[:int(sys.argv[1])]
    groups,model = join(ids)
    scores,paired,metrics = [],[],[]
    for task in ("all","normal","abnormal",*LIMIT):
        expired()
        data = [(d,a) for d,a in groups if task in ("all",d["task"],"normal" if d["task"] in ("object","analysis") else "abnormal")]
        boot = bootstrap([d["task"]+"/"+d["source"] for d,a in data])
        for arm in ARMS:
            base = [a[arm]["direct",0.] for d,a in data]
            for k,w in RULES:
                name = k if w==0 else k+str(w)
                v = [a[arm][k,w] for d,a in data]
                row = dict(model=model,task=task,arm=arm,prior=name,n=len(data))
                for z in v[0]:
                    x = np.asarray([a[z] for a in v])
                    f = np.sum if z in ("correct","both","four","sepboth","two","ties") else np.mean
                    row[z] = f(x)
                    if z in ("correct","four","two","bias") and w:
                        diff = x-np.array([a[z] for a in base])
                        low,high = np.percentile(f(diff[boot],1),[2.5,97.5])
                        paired.append(dict(model=model,task=task,arm=arm,prior=name,n=len(v),measure=z,
                                    delta=f(diff),lo=low,hi=high,up=(diff>0).sum(),down=(diff<0).sum()))
                scores.append(row)
                if task=="all":
                    metrics.append(metric("mmad.prior.match","mmad",model+"."+arm+"."+name,
                                          "strict_all",row["four"],"count","reading.csv"))
    table("reading.csv",scores)
    table("moves.csv",paired)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=ids,model=model,n=len(groups),equal=True,seed=2481,bootstrap=4096))


if __name__=="__main__":
    main()
