"""MU01. Within-pair image attribution and actual answers at two controlled orderings."""
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from identical.freeze import LIMIT,restore
from identical.read import ARMS
from multitask.grade import bootstrap,item
from multitask.release import SOURCES
from multitask.vqa import ABC
from scorecard import dump_metrics,metric,parents,read,table


def contrast(d,x,arm,tokens):
    # Columns = order, rows = image. Score the signed distance to the OTHER image's answer.
    margins = np.zeros((2,2))
    hit = np.zeros((2,2),bool)
    strict = np.zeros_like(hit)
    rival = np.zeros_like(hit)
    words = []
    valid = 0
    for i,u in enumerate(x["cases"]):
        row = []
        for j,(r,t) in enumerate(zip(u["arms"][arm]["answers"],d["views"],strict=True)):
            opts = t["options"]
            name,other = t["targets"][i],t["targets"][1-i]
            assert name!=other
            res = item(dict(answer=name,options=opts),r,tokens)
            z = res["resp"]
            margins[i,j] = r["scores"][ABC.index(name)]-r["scores"][ABC.index(other)]
            row.append(opts[ABC.index(z)] if z else None)
            valid+=res["valid"]
            hit[i,j] = res["hit"]
            strict[i,j] = res["strict"]
            rival[i,j] = z==other
        words.append(row)
    # Each sum is (score_A - score_B on A) - (score_A - score_B on B),
    # up to the sign fixed by this order. Text-only effects cancel exactly.
    dx = margins.mean(0)
    gap = np.abs(margins[0]-margins[1])*.5
    stable = [a==b and a is not None for a,b in words]
    flips = [a!=b and None not in (a,b) for a,b in zip(*words,strict=True)]
    return dict(hits=int(hit.sum()),both=int(hit.all(0).sum()),four=int(hit.all()),strict=int(strict.sum()),
                correct_swaps=int((hit[0]&hit[1]).sum()),flip=sum(flips),valid=valid,stable=sum(stable),
                reversed=int(rival.all(0).sum()),other=int((~(hit|rival)).sum()),to_rival=int(rival.sum()),
                sep=int((dx>0).sum()),sepboth=int(dx.min()>0),tied=int((dx==0).sum()),
                choose=int((margins>0).all(0).sum()),robust=int(margins.min()>0),
                evidence=dx.mean(),weak=dx.min(),bias=gap.mean(),order_shift=np.abs(np.diff(margins,axis=1)).mean(),
                exact_hits=int(hit[:,0].sum()),exact_both=int(hit[:,0].all()),exact_evidence=dx[0])


def collect(inputs):
    seen = set()
    jobs = []
    models,panels = set(),set()
    for rid in inputs:
        h = read(rid)
        frozen = h["frozen"]
        models.add(h["model"])
        panels.add(frozen)
        sample = restore(frozen,h["part"])
        data = read_jsonl(parent_file(rid,"cases.jsonl"))
        assert len(sample)==h["n"]==len(data) and h["side"]==392 and h["cap"]==8
        assert list(ARMS)==h["arms"] and h["calls"]==h["n"]*2*len(ARMS)
        for (d,rs),x in zip(sample,data,strict=True):
            assert d["uid"]==x["uid"] and x["uid"] not in seen
            seen.add(x["uid"])
            a,b = x["cases"]
            assert all(a[k]==b[k] for k in ("template","ids","positions"))
            assert a["visual"]!=b["visual"] and [a["image"],b["image"]]==d["digests"]
            for y in (a,b):
                z = y["arms"]
                assert z["full"]["content"]==y["visual"] and z["mean"]["content"]==z["post"]["content"]
                assert all(z[k]["selected"]==z["mean"]["selected"] for k in ("grid","tiled","post"))
                assert [len(z[k]["selected"]) for k in ARMS]==[196,98,49,49,49,1,49]
            jobs.append((d,{k:contrast(d,x,k,h["tokens"]) for k in ARMS},
                         sum(int(y["repair"] is not None) for y in (a,b))))
    assert len(panels)==len(models)==1
    return jobs,models.pop()


def aggregate(group,arm):
    v = [o[arm] for d,o,z in group]
    means = ("evidence","weak","bias","order_shift","exact_evidence")
    return {k:(np.mean if k in means else sum)([r[k] for r in v]) for k in v[0]}


def main():
    inputs = parents()[:int(sys.argv[1])]
    jobs,model = collect(inputs)
    overview,delta,parts,metrics = [],[],[],[]
    for task in ("all",*LIMIT):
        expired()
        g = [u for u in jobs if task in ("all",u[0]["task"])]
        if not g:
            continue
        ix = bootstrap([d["task"]+"/"+d["source"] for d,o,z in g])
        for a in ARMS:
            values = aggregate(g,a)
            overview.append(dict(model=model,task=task,arm=a,n=len(g),**values))
            metrics.append(metric("mmad.equaltext."+task,"mmad",model+"."+a,
                                  "both_orders",values["four"],"count","reading.csv"))
            for name in ("sepboth","four","robust","evidence","hits","both","flip"):
                obs = np.array([o[a][name] for d,o,z in g])
                for baseline in ("full","mean"):
                    if a==baseline:
                        continue
                    diff = obs-np.array([o[baseline][name] for d,o,z in g])
                    change = diff.mean() if name=="evidence" else diff.sum()
                    draws = diff[ix].mean(1) if name=="evidence" else diff[ix].sum(1)
                    low,high = np.percentile(draws,[2.5,97.5])
                    delta.append(dict(model=model,task=task,arm=a,baseline=baseline,measure=name,
                                      n=len(diff),up=(diff>0).sum(),down=(diff<0).sum(),delta=change,lo=low,hi=high))
            for kind in ("same","permuted","pilot","rest",*SOURCES):
                grp = [x for x in g if kind in (x[0]["source"],"same" if x[0]["same_order"] else "permuted",
                                                  "pilot" if x[0]["pilot"] else "rest")]
                if grp:
                    parts.append(dict(model=model,task=task,group=kind,arm=a,n=len(grp),**aggregate(grp,a)))
    table("reading.csv",overview)
    table("effects.csv",delta)
    table("slices.csv",parts)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=inputs,n=len(jobs),repair=sum(z for d,o,z in jobs),model=model,
                             bootstrap=4096,seed=2481))


if __name__=="__main__":
    main()
