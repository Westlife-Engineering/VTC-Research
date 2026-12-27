"""NH02. Re-evaluate the frozen density rule on the original independent question groups."""
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from multitask.grade import ALL,bootstrap,collect,item
from multitask.regions import areas
from multitask.release import BOX,load
from multitask.vqa import ABC
from reallocateqa.multiread import ARMS,SITES,SEED,locations,pieces
from scorecard import dump_metrics,metric,parents,read,table

EXTRA = ("full","local","global","grid","reference")
PLANS = ("mean","local","global","grid","own.detail")
COMPARE = (("own.detail","mean"),("own.detail","own.repeat"),("own.detail","mirror.detail"),
           ("own.detail","global"),("own.normal","mirror.normal"),("own.normal","normal"),
           ("own.repeat","mirror.repeat"))


def join(ids):
    base,old,run = ids
    ref,m = collect(read(base)["inputs"])
    check = read(old)["inputs"]
    assert check[0]==base
    prior = {r["id"]:r for rid in check[1:] for r in read_jsonl(parent_file(rid,"exchange.jsonl"))}
    h = read(run)
    assert h["arms"]==list(ARMS) and h["model"]==m and h["seed"]==SEED and h["cap"]==8
    assert h["calls"]==144*len(ARMS)
    trial = {q["id"]:q for q in read_jsonl(parent_file(run,"multi.jsonl"))}
    assert len(trial)==len(ref)==144
    boxes = load("mmad_bbox.json",BOX)
    out = []
    for r,y,t in ref:
        expired()
        x = trial.pop(r["id"])
        assert all(x[k]==y[k] for k in ("image","visual","refvis","values","template"))
        assert r["reference_sha256"]==x["reference"]
        a = x["arms"]
        assert a["mean"]==y["arms"]["mean"]
        z = locations(y["values"])
        assert z==x["design"]
        status = r["status"]
        coverage = {}
        if status=="abnormal":
            expected = prior.pop(r["id"])["arms"]["mean.normal"]
            assert a["normal"]==expected
            area = np.asarray(areas(boxes[r["id"]]),float)
            coverage = {k:area[v["hot"]].sum()/area.sum() for k,v in z.items()}
        for s in SITES:
            ix = [u[0] for u,v in pieces(z[s],"hot")]
            assert all(a[s+"."+k]["selected"]==ix for k in ("detail","normal","repeat"))
        a.update({k:y["arms"][k] for k in EXTRA})
        tasks = []
        for i,(q,(task,original)) in enumerate(zip(r["questions"],t,strict=True)):
            gt = ABC.index(q["answer"])
            n = len(q["options"])
            obs = {}
            for key,d in a.items():
                u = d["answers"][i]
                f = item(q,u,h["tokens"])
                if key in original:
                    assert f==original[key]
                scores = np.asarray(u["scores"][:n])
                f["gap"] = scores[gt]-np.delete(scores,gt).mean()
                obs[key] = f
            tasks.append((task,obs))
        out.append((r["source"],status,coverage,tasks))
    assert not trial and not prior
    return out,m


def summary(data,m):
    reads,moves,metrics = [],[],[]
    for t in ("all","normal","abnormal",*ALL):
        subset = []
        for source,state,cover,qs in data:
            q = [x for k,x in qs if t in ("all",state,k)]
            if q:
                subset.append((source,state,q))
        joint = sum([g for s,w,g in subset],[])
        meta = dict(model=m,task=t,n=len(joint),images=len(subset))
        ix = bootstrap([s+"/"+w for s,w,q in subset])
        for a in (*EXTRA,*ARMS):
            vals = [x[a] for x in joint]
            quantities = {k:sum(r[k] for r in vals) for k in ("hit","valid","strict","tie","limit")}
            reads.append(dict(**meta,arm=a,**quantities,gap=np.mean([r["gap"] for r in vals]),
                              margin=np.mean([r["margin"] for r in vals]),
                              whole=sum(all(x[a]["hit"] for x in q) for s,w,q in subset)))
            if t in ("all","abnormal","normal"):
                metrics.append(metric("mmad.group."+t,"mmad",m+"."+a,"hit",quantities["hit"],"count","read.csv"))
        for a,b in COMPARE:
            diff = np.asarray([x[a]["hit"]-x[b]["hit"] for x in joint])
            take = np.asarray([sum(x[a]["hit"]-x[b]["hit"] for x in q) for s,w,q in subset])
            image = np.asarray([int(all(x[a]["hit"] for x in q))-int(all(x[b]["hit"] for x in q)) for s,w,q in subset])
            added = np.asarray([sum(x[a]["gap"]-x[b]["gap"] for x in q) for s,w,q in subset])
            sizes = np.array([len(q) for s,w,q in subset])
            lo,hi = np.percentile(take[ix].sum(1),[2.5,97.5])
            gl,gh = np.percentile(added[ix].sum(1)/sizes[ix].sum(1),[2.5,97.5])
            moves.append(dict(**meta,arm=a,base=b,change=sum(x[a]["resp"]!=x[b]["resp"] for x in joint),
                              gain=(diff>0).sum(),loss=(diff<0).sum(),delta=diff.sum(),lo=lo,hi=hi,
                              whole_gain=(image>0).sum(),whole_loss=(image<0).sum(),gap=added.sum()/len(joint),gl=gl,gh=gh))
    return reads,moves,metrics


def preference(data,m):
    values = []
    for tag in ("normal","abnormal"):
        d = [row for row in data if row[1]==tag]
        for name,plans in (("old",PLANS[:-1]),("combined",PLANS),("pair",("mean","own.detail"))):
            gain = []
            for src,state,z,questions in d:
                hits = np.array([[x[p]["hit"] for task,x in questions] for p in plans])
                per_image = hits.sum(1).max()
                per_query = hits.max(0).sum()
                overlap = np.logical_and((hits[-1]>hits[0]).any(),(hits[-1]<hits[0]).any())
                gain.append([per_image,per_query,per_query-per_image,int(per_query>per_image),int(overlap)])
            values.append(dict(model=m,tag=tag,plans=name,images=len(d),n=sum(len(t) for s,u,z,t in d),
                               **dict(zip(("joint","separate","extra","conflicts","opposite"),
                                          np.sum(gain,0),strict=True))))
    return values


def main():
    ids = parents()[:3]
    data,m = join(ids)
    r,v,y = summary(data,m)
    table("read.csv",r)
    table("moves.csv",v)
    table("shared.csv",preference(data,m))
    coverage = []
    for side in SITES:
        for grp in ("all","below","above"):
            g = [(z,t) for s,u,z,t in data if u=="abnormal" and grp in
                 ("all","below" if z["own"]<.5 else "above")]
            if g:
                coverage.append(dict(model=m,selection=side,group=grp,images=len(g),cover=np.mean([z[side] for z,t in g]),
                                  loc=sum(x[side+".detail"]["hit"] for z,t in g for k,x in t if k=="loc"),
                                  loc_mean=sum(x["mean"]["hit"] for z,t in g for k,x in t if k=="loc")))
    table("coverage.csv",coverage)
    dump_metrics(y)
    save("summary.json",dict(inputs=ids,model=m,n=len(data),boot=4096,seed=2481))


if __name__=="__main__":
    main()
