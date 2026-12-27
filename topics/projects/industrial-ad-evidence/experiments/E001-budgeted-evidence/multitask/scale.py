"""MF06. Separate answer-logit scale, image response, and excess local sensitivity."""
import sys

import numpy as np

from common import expired, parent_file, read_jsonl, save
from multitask.exchange_score import CONDITIONS, SIZES, TASKS, join
from multitask.grade import bootstrap
from multitask.vqa import ABC
from scorecard import dump_metrics, metric, parents, read, table


def outcomes(logits):
    # Rows follow CONDITIONS. Columns are logits for the correct minus each incorrect option.
    y = np.asarray(logits)
    assert y.shape[0]==6 and y.shape[1] in (1,3) and np.isfinite(y).all()
    q,n,d,t,a,c = y
    def amplitude(x):
        return np.sqrt(np.mean(np.square(x)))
    def score(v):
        return (v[3]-v[2]+v[4]-v[5])/2
    def dist(x):
        return float(amplitude(x))
    def response(x):
        return (dist(q-x[0])+dist(n-x[1]))/2
    rank = (y>0).astype(float)+0.5*(y==0)
    # Score all answers, not just the nearest wrong alternative.
    avg = y.mean(1)
    return dict(scale=np.sqrt(np.mean(y[:2]**2)),whole=dist(q-n),
                baseline=float((q-n).mean()),nearest=score(y.min(1)),average=score(avg),
                reverse=avg[4]-avg[5],forward=avg[3]-avg[2],
                positive=(score(y)>0).mean(),tie=(score(y)==0).mean(),
                rank=score(rank.mean(1)),win_all=int((score(y)>0).all()),
                target=response((d,a)),placebo=response((t,c)),
                drift=dist(score(y)),corrected=float(np.abs(score(y)).mean()))


def sample(x,indices):
    m = x[indices].mean(1)
    assert np.isfinite(m).all()
    return m


def estimate(records,indices):
    z = {k:sample(np.array([v[k] for v in records]),indices) for k in records[0]}
    assert all((z[k]>0).all() for k in ("whole","scale","target","placebo"))
    z["share"] = z["target"]/(z["target"]+z["placebo"])
    for key in ("average","nearest","target","placebo","whole","drift"):
        z[key+"_scale"] = z[key]/z["scale"]
        if key!="whole":
            z[key+"_whole"] = z[key]/z["whole"]
    return z


def source(rid):
    raw = read(rid)["inputs"]
    groups,model,skips = join(raw)
    assert not skips and len(groups)==96
    index = {d["id"]:d for run in raw[1:] for d in read_jsonl(parent_file(run,"exchange.jsonl"))}
    assert len(index)==len(groups)
    data = []
    for r,u,items in groups:
        d = index[r["id"]]
        assert d["questions"]==[q["id"] for q in r["questions"]]
        out = {}
        for j,(q,t) in enumerate(zip(r["questions"],items,strict=True)):
            hit = ABC.index(q["answer"])
            k = len(q["options"])
            for arm in SIZES:
                y = np.asarray([d["arms"][arm+"."+a]["answers"][j]["scores"][:k] for a in CONDITIONS])
                v = y[:,[hit]]-np.delete(y,hit,1)
                assert np.array_equal(v.min(1),[items[t][arm,a]["margin"] for a in CONDITIONS])
                out[t,arm] = outcomes(v)
        data.append((r["source"],u,out))
    return data,model


def main():
    out,metrics = [],[]
    for rid in parents()[:2]:
        data,model = source(rid)
        for group in ("all","matched","contained"):
            g = [v for v in data if group=="all" or (group=="matched" and v[1]["radial"]==0)
                 or (group=="contained" and v[1]["fraction"]==1)]
            boot = np.vstack([np.arange(len(g))[None],bootstrap([s for s,r,x in g])])
            for t in TASKS:
                expired()
                est = {a:estimate([v[t,a] for s,r,v in g],boot) for a in SIZES}
                for name,vec in est["full"].items():
                    other = est["mean"][name]
                    lo,hi = np.percentile((other-vec)[1:],[2.5,97.5])
                    out.append(dict(model=model,group=group,task=t,n=len(g),measure=name,
                                    full=vec[0],mean=other[0],delta=other[0]-vec[0],lo=lo,hi=hi))
                    if group=="all" and name in ("share","average_scale","average_whole","rank"):
                        metrics.append(metric("mmad.norm."+t,"mmad",model,name+"_delta",
                                              other[0]-vec[0],"difference","scaled.csv"))
    table("scaled.csv",out)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=parents()[:2],n=len(out),seed=2481,bootstrap=4096,roles=list(CONDITIONS)))


if __name__=="__main__":
    main()
