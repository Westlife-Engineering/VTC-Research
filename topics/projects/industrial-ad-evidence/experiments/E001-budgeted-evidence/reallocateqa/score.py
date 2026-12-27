"""ND01. Match the coarsened background for every local-detail and repetition control."""
import csv
from itertools import product
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from identical.freeze import restore
from identical.grade import contrast
from multitask.grade import bootstrap
from multitask.release import BOX,load
from reallocateqa.measure import ARMS,REGIONS,TYPE,MASS
from reallocateqa.plan import SEED,pieces,plan
from scorecard import dump_metrics,metric,parents,read,table

TASKS = ("loc","class","describe","reason")


def join(inputs):
    original,geometry,*runs = inputs
    base = read(original)
    model = base["model"]
    boxes = load("mmad_bbox.json",BOX)
    ref = {x["uid"]:x for k in base["inputs"] for x in read_jsonl(parent_file(k,"cases.jsonl"))}
    with parent_file(geometry,"pairs.csv").open() as f:
        loc = {int(r["rank"]):r for r in csv.DictReader(f)}
    assert len(loc)==40 and sum(r["core"]=="True" for r in loc.values())==19
    allrows = []
    for rid in runs:
        h = read(rid)
        assert h["arms"]==list(ARMS) and h["model"]==model and h["seed"]==SEED and h["cap"]==8
        assert h["calls"]==2*(h["n"]*len(ARMS)+1)
        jobs = [(d,rs) for d,rs in restore(h["frozen"],h["part"]) if d["task"] in h["task"].split(",")]
        raw = read_jsonl(parent_file(rid,"density.jsonl"))
        assert len(jobs)==len(raw)==h["n"]
        for (d,rs),x in zip(jobs,raw,strict=True):
            expired()
            assert d["uid"]==x["uid"] and d["task"] in TASKS
            truth = ref.pop(x["uid"])
            b = [boxes[r["id"]] for r in rs]
            z = plan(b,d["uid"])
            inv = plan(b[::-1],d["uid"])
            assert x["design"]==z and all(z[p]==inv[p] for p in ("hot","cold","coarse"))
            for t,g in zip(truth["cases"],x["cases"],strict=True):
                assert all(t[k]==g[k] for k in ("image","visual","repair","template"))
                for a in ("full","mean"):
                    assert t["arms"][a]==g["arms"][a]
                for region,typ in product(REGIONS,TYPE):
                    p = pieces(z,region)
                    u,v = [g["arms"][".".join((region,typ,w))] for w in MASS]
                    assert all(u[s]==v[s] for s in ("selected","content","area"))
                    assert u["selected"]==[s[0] for s,other in p] and u["area"]==[len(s) for s,other in p]
            fields = {k:contrast(d,x,k,h["tokens"]) for k in ARMS}
            core = False
            if d["task"]=="loc":
                mark = loc[d["rank"]]
                assert mark["source"]==d["source"]
                core = mark["core"]=="True"
            allrows.append((d,z,core,fields))
    return allrows,model


def key(u,v,w):
    return ".".join((u,v,w))


def effects():
    for region in REGIONS:
        for mass in MASS:
            yield f"detail.{region}.{mass}",[key(region,"detail",mass)],[key(region,"repeat",mass)]
            yield f"total.{region}.{mass}",[key(region,"detail",mass)],["mean"]
        for kind in TYPE:
            yield f"area.{region}.{kind}",[key(region,kind,"area")],[key(region,kind,"raw")]
    for mass in MASS:
        for kind in TYPE:
            yield f"site.{kind}.{mass}",[key("hot",kind,mass)],[key("cold",kind,mass)]
        yield f"interaction.{mass}",[key("hot","detail",mass),key("cold","repeat",mass)],[
            key("hot","repeat",mass),key("cold","detail",mass)]


def score(rows,model):
    scores,placements,contrasts,metrics = [],[],[],[]
    for g in ("all","core","otherloc","clean","pilot","rest",*TASKS):
        subset = [(d,z,o) for d,z,c,o in rows if g in ("all",d["task"],"core" if c else
                  "otherloc" if d["task"]=="loc" else "","clean" if z["clean"] else "",
                  "pilot" if d["pilot"] else "rest")]
        if not subset:
            continue
        expired()
        n = len(subset)
        idx = bootstrap([d["task"] if n<=24 else d["task"]+"/"+d["source"] for d,z,o in subset])
        meta = dict(model=model,group=g,n=n)
        placements.append(dict(**meta,clean=sum(z["clean"] for _,z,_ in subset),
                          **{k:np.mean([z[k] for d,z,o in subset]) for k in
                             ("hot_frac","cold_frac","merged_frac","occupied","distance")}))
        for a in ARMS:
            result = {k:(np.mean if k in ("evidence","bias","weak","order_shift") else np.sum)(
                [o[a][k] for d,z,o in subset]) for k in
                ("hits","both","four","robust","valid","flip","sepboth","evidence","bias","weak","order_shift")}
            scores.append(dict(**meta,arm=a,**result))
            if g=="all":
                metrics.append(metric("mmad.density","mmad",model+"."+a,"response",
                                      result["evidence"],"logit","guided.csv"))
        for name,plus,minus in effects():
            for k in ("evidence","hits","four","sepboth","robust"):
                f = np.mean if k=="evidence" else np.sum
                a = np.array([sum(o[u][k] for u in plus)-sum(o[u][k] for u in minus) for d,z,o in subset])
                low,high = np.percentile(f(a[idx],1),[2.5,97.5])
                contrasts.append(dict(**meta,contrast=name,measure=k,delta=f(a),lo=low,hi=high,
                                      up=(a>0).sum(),down=(a<0).sum()))
    return scores,placements,contrasts,metrics


def main():
    raw = parents()[:int(sys.argv[1])]
    data,model = join(raw)
    scores,placements,contrasts,metrics = score(data,model)
    table("guided.csv",scores)
    table("placement.csv",placements)
    table("effects.csv",contrasts)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=raw,n=len(data),model=model,seed=2481,bootstrap=4096))


if __name__=="__main__":
    main()
