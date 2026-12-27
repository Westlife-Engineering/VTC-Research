"""NH01. Check exact objective and layout for every run, score queries without selecting examples."""
from collections import Counter
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from identical.grade import contrast
from identical.freeze import restore
from multitask.grade import bootstrap
from multitask.regions import areas
from multitask.release import BOX,load
from reallocateqa.automatic import ARMS,BLOCKS,POLICY,SEED,decide,random_plan
from reallocateqa.plan import pieces
from scorecard import dump_metrics,metric,parents,read,table

FIXED = ("full","mean2","grid","post")
NAMES = ("hits","sepboth","four","robust","evidence","bias","valid")
BLOCK_ID = {tuple(v.tolist()):i for i,v in enumerate(BLOCKS)}


def score_plan(z,obj,area):
    hot,merged = z["hot"],z["coarse"]
    blocks = [BLOCK_ID[tuple(g)] for g in merged]
    coarse = [i for g in merged for i in g]
    assert not set(hot)&set(coarse)
    report = {}
    for u,(x,y) in obj.items():
        a,b = np.array(x),np.array(y)
        diff = a[hot].sum()-b[blocks].sum()
        report[u] = diff/a.sum()
    if area is not None:
        report.update(hot=area[hot].sum(),coarse=area[coarse].sum(),touch=float(area[hot].sum()>0),
                      half=float(area[hot].sum()>=.5))
    return report


def join(ids):
    original,rid = ids
    ref,trial = read(original),read(rid)
    assert trial["model"]==ref["model"]=="7B" and trial["arms"]==list(ARMS)
    assert trial["calls"]==trial["n"]*2*len(ARMS) and trial["cap"]==8
    assert trial["seed"]==SEED and trial["part"]=="all" and trial["n"]==129
    anchors = {z["uid"]:z for p in ref["inputs"] for z in read_jsonl(parent_file(p,"cases.jsonl"))}
    batch = read_jsonl(parent_file(rid,"unsupervised.jsonl"))
    boxes = load("mmad_bbox.json",BOX)
    groups = []
    refs = Counter()
    for (d,rs),z in zip(restore(trial["frozen"]),batch,strict=True):
        expired()
        assert z["uid"]==d["uid"]
        prior = anchors.pop(z["uid"])
        scores = {k:contrast(d,z,k,trial["tokens"]) for k in ARMS}
        scores.update({k:contrast(d,prior,k,trial["tokens"]) for k in FIXED})
        layouts = []
        for j,(s,t,r) in enumerate(zip(z["cases"],prior["cases"],rs,strict=True)):
            assert all(t[k]==s[k] for k in ("image","visual","repair","template"))
            assert t["arms"]["mean"]==s["arms"]["mean"]
            assert r["reference_sha256"]==s["reference"]!=s["image"]
            refs[r["reference_sha256"]]+=1
            other = z["cases"][1-j]
            plans,obj = s["plans"],s["objectives"]
            for k in POLICY:
                assert plans[k]==decide(*map(np.array,obj[k]))
            assert random_plan(s["image"])==plans["random"]
            area = None
            if r["status"]=="abnormal":
                a = np.array(areas(boxes[r["id"]]),float)
                area = a/a.sum()
            measures = {}
            for k in ARMS[1:]:
                policy = k.split(".")[0]
                design = (other if k.endswith(".switch") else s)["plans"][policy]
                expected = [i[0] for i,b in pieces(design,"hot")]
                assert s["arms"][k]["selected"]==expected
                item = score_plan(design,obj,area)
                item.update(shared=len(set(design["hot"])&set(other["plans"][policy]["hot"])),
                            same_grid=len(set(design["hot"])&set(plans["reconstruct"]["hot"])))
                if policy in POLICY:
                    own = score_plan(plans[policy],obj,area)[policy]
                    assert own>=item[policy]-1.e-9
                measures[k] = item
            layouts.append(measures)
        groups.append((d,scores,layouts))
    assert not anchors and len(groups)==129
    return groups,dict(refs=len(refs),repeat=max(refs.values()),uses=sum(refs.values()))


def summarize(groups):
    reads,layouts,moves,metrics = [],[],[],[]
    for name in ("all","abnormal","normal","loc","class","describe","reason","object","analysis"):
        expired()
        g = [(d,y,a) for d,y,a in groups if name in ("all",d["task"],
                         "normal" if d["task"] in ("object","analysis") else "abnormal")]
        assert g
        boot = bootstrap([d["task"]+"/"+d["source"] if len(g)>24 else d["task"] for d,y,a in g])
        meta = dict(group=name,n=len(g))
        for k in (*FIXED,*ARMS):
            def stat(m):
                return np.mean if m in ("evidence","bias") else np.sum
            val = {m:np.array([y[k][m] for d,y,a in g]) for m in NAMES}
            reads.append(dict(**meta,arm=k,**{m:stat(m)(q) for m,q in val.items()}))
            if name in ("normal","abnormal","all"):
                metrics.append(metric("mmad.allocate."+name,"mmad",k,"correct",val["hits"].sum(),"count","read.csv"))
            if k in ARMS[1:]:
                samples = [q[k] for d,y,a in g for q in a]
                row = {m:np.mean([q[m] for q in samples]) for m in
                       ("reconstruct","weighted","anomaly","shared","same_grid")}
                anomaly = [q for q in samples if "hot" in q]
                row.update(annotated=len(anomaly))
                row.update({m:np.mean([q[m] for q in anomaly]) if anomaly else ""
                            for m in ("hot","coarse","touch","half")})
                layouts.append(dict(**meta,arm=k,**row))
            if k not in ARMS[1:]:
                continue
            for base in (["mean",k.replace(".own",".switch")] if k.endswith(".own") else ["mean"]):
                for m in ("hits","four","sepboth","evidence"):
                    change = val[m]-np.array([y[base][m] for d,y,a in g])
                    low,high = np.percentile(stat(m)(change[boot],1),[2.5,97.5])
                    moves.append(dict(**meta,arm=k,base=base,measure=m,delta=stat(m)(change),
                                   lo=low,hi=high,up=(change>0).sum(),down=(change<0).sum()))
    return reads,layouts,moves,metrics


def main():
    ids = parents()[:2]
    groups,reference = join(ids)
    reads,layouts,moves,metrics = summarize(groups)
    table("read.csv",reads)
    table("layout.csv",layouts)
    table("moves.csv",moves)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=ids,n=len(groups),bootstrap=4096,seed=2481,**reference))


if __name__=="__main__":
    main()
