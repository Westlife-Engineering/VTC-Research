"""NB01. Can a fixed answer offset turn visual discrimination into a correct decision?"""
from collections import Counter
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from multitask.exchange_score import join as exchange
from multitask.grade import ALL,bootstrap
from multitask.prior_score import join
from multitask.vqa import ABC
from scorecard import dump_metrics,metric,parents,read,table

METHODS = ("full","mean","grid","local","global")
CONTROL = ("text","blank","wrong","reference")
RULES = (("direct",0.),)+tuple((k,w) for k in CONTROL for w in (.5,1.))


def unpack(ids):
    raw = read(ids[0])["inputs"]
    swap = read(ids[1])["inputs"]
    data,model = join(raw)
    g,m,skips = exchange(swap)
    assert read(swap[0])["inputs"]==raw[:-1] and m==model and not skips
    assert len(data)==144 and len(g)==96
    priors = {d["id"]:d for d in read_jsonl(parent_file(raw[-1],"answers.jsonl"))}
    norms = {d["id"]:d for rid in swap[1:] for d in read_jsonl(parent_file(rid,"exchange.jsonl"))}
    pool = []
    for r,d,tasks in data:
        p = priors[r["id"]]
        for i,(q,(t,by)) in enumerate(zip(r["questions"],tasks,strict=True)):
            n = len(q["options"])
            gold = ABC.index(q["answer"])
            select = lambda arms:{k:np.asarray(z["answers"][i]["scores"][:n]) for k,z in arms.items()}
            z = select(d["arms"])
            z.update({k:np.asarray(a[i]["scores"][:n]) for k,a in p["arms"].items()})
            assert all(k=="layout" or int(score(v,gold)["hit"])==by[k]["strict"] for k,v in z.items())
            if r["status"]=="abnormal":
                x = norms[r["id"]]
                assert x["template"]==d["template"] and x["questions"]==d["questions"]
                u = select(x["arms"])
                assert np.array_equal(u["full.normal"],z["reference"])
                z["same49"] = u["mean.normal"]
            pool.append(dict(uid=r["id"],source=r["source"],status=r["status"],t=t,target=gold,
                             values=z,prompt=d["template"][i]))
    return pool,model


def score(v,t):
    z = np.delete(v,t)
    margin = v[t]-z.max()
    return dict(hit=int(margin>0),margin=margin,gap=v[t]-z.mean(),tie=int(margin==0),
                top=int(v.argmax()) if (v==v.max()).sum()==1 else -1)


def pack(group,arm,kind,scale):
    out = []
    for r in group:
        z,t = r["values"],r["target"]
        original = z[arm]
        v = original-scale*z[kind] if scale else original
        a,b,c = [score(x,t) for x in (v,original,z["full"])]
        out.append(dict(**a,original=b["hit"],baseline=c["hit"],changed=int(a["top"]!=b["top"])))
    return out


def summarize(group,obs,other,boot):
    x,b,f,c = [np.array([v[k] for v in obs],bool) for k in ("hit","original","baseline","changed")]
    y = np.array([v["hit"] for v in other],bool)
    a = x.astype(int)-b
    sums = np.zeros(len(boot[0]))
    for i,t in enumerate(boot[1]):
        sums[t]+=a[i]
    lo,hi = np.percentile(sums[boot[2]].sum(1),[2.5,97.5])
    return dict(n=len(obs),images=len(sums),distinct=len({d["prompt"] for d in group}),
                correct=x.sum(),base=b.sum(),full=f.sum(),full_adjusted=y.sum(),
                gap_full=x.sum()-y.sum(),gain=(x&~b).sum(),loss=(~x&b).sum(),net=a.sum(),low=lo,high=hi,
                changed=c.sum(),tie=sum(d["tie"] for d in obs),
                rescued=(x&~b&f).sum(),new=(x&~b&~f).sum(),lost=(~x&b&f).sum(),
                margin=np.mean([d["margin"] for d in obs]),gap=np.mean([d["gap"] for d in obs]))


def split(group):
    ids,idx,labels = {},[],[]
    for r in group:
        if r["uid"] not in ids:
            ids[r["uid"]] = len(ids)
            labels.append(r["source"]+"/"+r["status"])
        idx.append(ids[r["uid"]])
    return ids,idx,bootstrap(labels)


def main():
    ids = parents()[:int(sys.argv[1])]
    pool,model = unpack(ids)
    results,control,metrics = [],[],[]
    for t in ("all","normal","abnormal",*ALL):
        expired()
        group = [r for r in pool if t in ("all",r["status"],r["t"])]
        boot = split(group)
        for k,scale in RULES:
            alt = pack(group,"full",k,scale)
            for arm in METHODS:
                obs = alt if arm=="full" else pack(group,arm,k,scale)
                v = summarize(group,obs,alt,boot)
                results.append(dict(model=model,task=t,arm=arm,source=k,weight=scale,**v))
                if t in ("all","abnormal","normal"):
                    metrics.append(metric("mmad.adjust."+t,"mmad",model+"."+arm+"."+k+"."+str(scale),
                                          "strict",v["correct"],"count","read.csv"))
        for arm,k in (("mean","same49"),("global","layout")):
            if any(k not in r["values"] for r in group):
                continue
            for scale in (.5,1.):
                vals = pack(group,arm,k,scale)
                v = summarize(group,vals,pack(group,"full","reference",scale),boot)
                control.append(dict(model=model,task=t,arm=arm,source=k,weight=scale,**v))
    table("read.csv",results)
    table("matched.csv",control)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=ids,model=model,n=len(pool),seed=2481,bootstrap=4096,
                             fraction="candidate only, ties incorrect"))


if __name__=="__main__":
    main()
