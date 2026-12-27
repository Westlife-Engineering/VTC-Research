"""NF01. Compare prior weights, spatial copies, raw detail at matched placements."""
import sys

import numpy as np
import torch

from common import expired,parent_file,read_jsonl,save
from engine import tensor_hash
from identical.grade import contrast
from multitask.grade import bootstrap
from reallocateqa.score import join as density
from reallocateqa.weight import ARMS,SEED,weights
from scorecard import dump_metrics,metric,parents,read,table


def compare(ids):
    nd,w = ids
    base,run = read(nd),read(w)
    assert run["arms"]==list(ARMS) and run["seed"]==SEED and run["cap"]==8
    assert run["calls"]==2*(1+len(ARMS)*run["n"])
    plans,model = density(base["inputs"])
    assert run["model"]==model and base["model"]==model and run["n"]==len(plans)
    cases = {x["uid"]:x for p in base["inputs"][2:] for x in read_jsonl(parent_file(p,"density.jsonl"))}
    data = {x["uid"]:x for x in read_jsonl(parent_file(w,"weights.jsonl"))}
    out = []
    for d,z,core,old in plans:
        expired()
        x,y = data.pop(d["uid"]),cases.pop(d["uid"])
        assert x["design"]==y["design"]==z
        for s,t in zip(x["cases"],y["cases"],strict=True):
            assert all(t[k]==s[k] for k in ("image","visual","repair","template"))
            assert all(t["arms"]["mean"][k]==s[k] for k in ("content","selected"))
            assert t["arms"]["mean"]["answers"]==s["arms"]["mean"]["answers"]
            for name in ARMS:
                assert tensor_hash(torch.tensor(weights(z,name),dtype=torch.float32))==s["arms"][name]["weight"]
        a = {k:contrast(d,x,k,run["tokens"]) for k in ARMS}
        assert a["mean"]==old["mean"]
        out.append((d,z,core,{**old,**a}))
    assert not cases and not data
    return out,model


def contrasts():
    yield "coarse","shrink","mean"
    for u in ("hot","cold"):
        yield "up."+u,u+".only","mean"
        yield "prior."+u,u+".both","mean"
        yield "copy."+u,u+".repeat.raw",u+".both"
        yield "native."+u,u+".detail.raw",u+".both"
    for v in ("only","both","repeat.raw","detail.raw","repeat.area"):
        yield "site."+v,"hot."+v,"cold."+v


def stats(data,model):
    results,moves,match,metrics = [],[],[],[]
    for group in ("all","loc","core","class","rest","clean","otherloc"):
        g = [(d,o) for d,z,c,o in data if group in ("all",d["task"],"core" if c else
             "otherloc" if d["task"]=="loc" else "","clean" if z["clean"] else "","" if d["pilot"] else "rest")]
        assert g
        expired()
        meta = dict(model=model,group=group,n=len(g))
        ix = bootstrap([d["task"] if len(g)<=24 else d["task"]+"/"+d["source"] for d,o in g])
        values = {k:{s:np.array([o[k][s] for d,o in g]) for s in
                    ("evidence","bias","hits","valid","sepboth","four","robust")} for k in g[0][1]}
        def f(k):
            return np.mean if k in ("evidence","bias") else np.sum
        for k,v in values.items():
            results.append(dict(**meta,arm=k,**{m:f(m)(a) for m,a in v.items()}))
            if group=="all" and k in ARMS:
                metrics.append(metric("mmad.site.prior","mmad",model+"."+k,"evidence",
                                      v["evidence"].mean(),"logit","read.csv"))
        for name,after,before in contrasts():
            for what in ("evidence","hits","four","sepboth"):
                diff = values[after][what]-values[before][what]
                lo,hi = np.percentile(f(what)(diff[ix],1),[2.5,97.5])
                moves.append(dict(**meta,contrast=name,measure=what,delta=f(what)(diff),lo=lo,hi=hi,
                                  up=(diff>0).sum(),down=(diff<0).sum()))
        # Trial-by-trial similarity on the difference between hot and cold layouts.
        for treatment in ("both","only","repeat.area","detail.raw"):
            def movement(k):
                return values["hot."+k]["evidence"]-values["cold."+k]["evidence"]
            a,b = movement(treatment),movement("repeat.raw")
            match.append(dict(**meta,method=treatment,cos=a@b/np.linalg.norm(a)/np.linalg.norm(b),
                           corr=np.corrcoef(a,b)[0,1],relative=1-np.sum((a-b)**2)/np.sum(b**2),
                           abs=np.abs(a-b).mean(),base=np.abs(b).mean(),same=(a*b>0).sum()))
    return results,moves,match,metrics


def main():
    ids = parents()[:2]
    data,model = compare(ids)
    results,moves,match,metrics = stats(data,model)
    table("read.csv",results)
    table("moves.csv",moves)
    table("match.csv",match)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=ids,n=len(data),model=model,bootstrap=4096,seed=2481))


if __name__=="__main__":
    main()
