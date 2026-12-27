"""NZ01. Independent task readout and matched factorial swaps of projected regions."""
from itertools import combinations

import numpy as np

from common import expired,parent_file,read_jsonl,save
from multitask.grade import ALL,TASK,bootstrap,item
from multitask.panel import panel
from multitask.regions import areas
from multitask.release import BOX,load
from multitask.vqa import ABC
from reallocateqa.plan import pieces
from reallocateqa.multiread import locations
from scorecard import dump_metrics,metric,parents,read,table
from surround.measure import SIZES,coarse

SCALE = dict(mean=49,qq=49,rr=49,**SIZES)
COMP = (("near","qq"),("near","bins"),("near","peak"),("near","mirror"),("near","control"),
        ("near","outer"),("qr","near"),("qr","qq"),("qr","rr"),("rq","rr"),("qq","rq"),
        ("qq","rr"),("qq","mean"),("qr","rq"),("bins","mean"),("peak","bins"),("outer","qq"))


def check(arm,base):
    z = locations(base["values"])
    assert z==base["design"]
    spans = pieces(z["own"],"hot")
    loc = [s[0] for s,o in spans if len(s)==1]
    out = [s[0] for s,o in spans if len(s)>1]
    all_ix = sorted(loc+out)
    ids = dict(qr=all_ix,rq=all_ix,near=loc,control=loc,outer=out,
               mirror=sorted(195-i for i in loc),bins=[g[0] for g in coarse()],
               peak=sorted(sorted(range(196),key=lambda k:-base["values"][k])[:16]))
    assert tuple(arm)==tuple(SIZES)
    for k,v in arm.items():
        assert ids[k]==v["selected"] and len(ids[k])==SIZES[k]
    for k in ("own.detail","own.normal"):
        assert all_ix==base["arms"][k]["selected"]
    return z["own"]["hot"]


def assemble(ids):
    frozen,original = ids[:2]
    runs = ids[2:4]
    b = read(original)
    old = {r["id"]:r for r in read_jsonl(parent_file(original,"multi.jsonl"))}
    assert len(old)==b["n"]==144 and b["panel"]==frozen
    obs = {}
    src = []
    for run in runs:
        h = read(run)
        assert h["base"]==original and h["panel"]==frozen and h["tokens"]==b["tokens"]
        assert h["model"]==b["model"] and h["n"]==72 and h["cap"]==8 and h["sizes"]==SIZES
        assert h["calls"]==len(SIZES)*h["n"]+2 and len(h["checks"])==len(SIZES)*2
        jobs = panel(frozen,"all",h["source"])
        src.append(h["source"])
        for d,j in zip(read_jsonl(parent_file(run,"cases.jsonl")),jobs,strict=True):
            assert d["id"]==j["id"] and j["id"] not in obs
            obs[d["id"]] = d
    assert sorted(src)==["01","23"] and len(obs)==144
    boxes = load("mmad_bbox.json",BOX)
    data = []
    for row in panel(frozen):
        expired()
        new = obs.pop(row["id"])
        base = old.pop(row["id"])
        assert row["sha256"]==new["image"]==base["image"]
        assert row["reference_sha256"]==new["reference"]==base["reference"]
        sel = check(new["arms"],base)
        arms = dict(mean=base["arms"]["mean"],qq=base["arms"]["own.detail"],rr=base["arms"]["own.normal"],**new["arms"])
        assert all(len(a["answers"])==len(row["questions"]) for a in arms.values())
        status = row["status"]
        cover = None
        if status=="abnormal":
            v = np.array(areas(boxes[row["id"]]))
            cover = float(v[sel].sum()/v.sum())
        questions = []
        for i,q in enumerate(row["questions"]):
            t = TASK[q["task"]]
            if t=="ad":
                t += ".bad" if status=="abnormal" else ".good"
            n = len(q["options"])
            g = ABC.index(q["answer"])
            record = {}
            for k,z in arms.items():
                u = z["answers"][i]
                a = item(q,u,h["tokens"])
                logits = np.array(u["scores"][:n])
                a["gap"] = logits[g]-np.delete(logits,g).mean()
                record[k] = a
            questions.append((t,record))
        data.append((row["source"],status,cover,questions))
    assert not obs and not old
    return data,b["model"]


def effects(d):
    a,b,c,r = [d[k] for k in ("qq","qr","rq","rr")]
    # Exact two-region decomposition, averaging both replacement orders.
    hot = ((b-r)+(a-c))/2
    rest = ((c-r)+(a-b))/2
    assert abs(hot+rest-(a-r))<1e-8
    return dict(local=hot,outer=rest,excess=hot-rest,interaction=a-b-c+r,
                total=a-r,local_first=b-r,outer_first=c-r)


def interval(g,idx,denom=1):
    a = np.array(g)
    p = np.percentile(a[idx].sum(1)/denom,[2.5,97.5])
    return float(p[0]),float(p[1])


def score(data,model):
    counts,moves,parts,sharing,metrics = [],[],[],[],[]
    for t in ("all","abnormal","normal",*ALL,"overlap","miss"):
        block = []
        for src,state,cover,qs in data:
            band = "normal" if cover is None else "overlap" if cover>0 else "miss"
            x = [q for task,q in qs if t in ("all",state,task,band)]
            if x:
                block.append((src,state,x))
        if not block:
            continue
        expired()
        questions = [q for src,state,g in block for q in g]
        n = len(questions)
        meta = dict(model=model,task=t,n=n,images=len(block))
        idx = bootstrap([s+"/"+state for s,state,q in block])
        denom = np.array([len(q) for s,state,q in block])[idx].sum(1)
        for k,width in SCALE.items():
            vals = [q[k] for q in questions]
            quantities = {u:sum(r[u] for r in vals) for u in ("hit","valid","strict","tie","limit")}
            counts.append(dict(**meta,arm=k,width=width,**quantities,gap=np.mean([r["gap"] for r in vals]),
                               whole=sum(all(q[k]["hit"] for q in g) for _,__,g in block)))
            if t in ("all","normal","abnormal"):
                metrics.append(metric("surround "+model+" "+t,"mmad",k,"carrier answer matches",quantities["hit"],"count","read.csv"))
        for arm,base in COMP:
            def outcome(q):
                return q[arm]["hit"]-q[base]["hit"]
            vs = np.array([outcome(q) for q in questions])
            dif = [sum(outcome(q) for q in g) for _,__,g in block]
            net = sum(dif)
            lo,hi = interval(dif,idx)
            whole = np.array([int(all(q[arm]["hit"] for q in g))-int(all(q[base]["hit"] for q in g)) for _,__,g in block])
            moves.append(dict(**meta,arm=arm,base=base,gain=(vs>0).sum(),loss=(vs<0).sum(),net=net,lo=lo,hi=hi,
                              win=(whole>0).sum(),lost=(whole<0).sum(),
                              change=sum(q[arm]["resp"]!=q[base]["resp"] for q in questions)))
        for metric_ in ("hit","gap"):
            values = [[effects({k:q[k][metric_] for k in ("qq","qr","rq","rr")}) for q in g] for _,__,g in block]
            for label in values[0][0]:
                v = [sum(a[label] for a in g) for g in values]
                unit = metric_=="hit"
                lo,hi = interval(v,idx,1 if unit else denom)
                parts.append(dict(**meta,kind=metric_,term=label,value=sum(v)/(1 if unit else n),lo=lo,hi=hi))
        if t not in ("abnormal","normal"):
            continue
        for a,b in (("near","qq"),("near","bins"),("near","peak"),("near","outer"),("qr","rq")):
            for label,other in combinations(sorted({task for _,st,c,g in data if st==t for task,x in g}),2):
                records = []
                for _,state,c,g in data:
                    if state!=t:
                        continue
                    left = [x for task,x in g if task==label]
                    right = [x for task,x in g if task==other]
                    if len(left)!=1 or len(right)!=1:
                        continue
                    x,y = left[0],right[0]
                    da,db = x[a]["hit"]-x[b]["hit"],y[a]["hit"]-y[b]["hit"]
                    records.append([int(da>0 and db<0),int(da<0 and db>0),int(da>0 and db>0),int(da<0 and db<0)])
                if records:
                    sharing.append(dict(model=model,state=t,arm=a,base=b,first=label,second=other,n=len(records),
                                        **dict(zip(("first_only","second_only","both_win","both_lose"),np.sum(records,0),strict=True))))
    return counts,moves,parts,sharing,metrics


def main():
    ids = parents()
    data,m = assemble(ids)
    answers,moves,parts,sharing,metrics = score(data,m)
    table("read.csv",answers)
    table("moves.csv",moves)
    table("parts.csv",parts)
    table("sharing.csv",sharing)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=ids,n=len(data),model=m,bootstrap=4096,seed=2481,sizes=SCALE,
                             scope="image-question groups, donor inputs inherit query target only as diagnostic"))


if __name__=="__main__":
    main()
