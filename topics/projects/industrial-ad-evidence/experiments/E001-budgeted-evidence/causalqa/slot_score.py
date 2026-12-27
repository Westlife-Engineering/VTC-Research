"""MZ02. Same key count, distinct roles. All state and answer controls must match."""
import sys

import numpy as np

from causalqa.slots import MODES,BUDGETS
from causalqa.grade import sum_rows
from common import expired,parent_file,read_jsonl,save
from identical.freeze import restore
from identical.grade import contrast
from multitask.grade import bootstrap
from scorecard import dump_metrics,metric,parents,read,table


def collect(inputs):
    ref,run = inputs
    old = read_jsonl(parent_file(ref,"causal.jsonl"))
    new = read_jsonl(parent_file(run,"slots.jsonl"))
    h = read(run)
    assert h["model"]==read(ref)["model"] and h["cap"]==8 and h["modes"]==list(MODES)
    assert h["calls"]==h["n"]*2*len(MODES)*len(BUDGETS)
    jobs = restore(h["frozen"],h["part"])
    assert len(jobs)==h["n"]==len(new)==len(old)
    out = []
    for i,((d,rows),a,b) in enumerate(zip(jobs,old,new,strict=True)):
        expired()
        assert d["uid"]==a["uid"]==b["uid"]
        assert b["cases"][0]["slots"]==b["cases"][1]["slots"]
        roles = b["cases"][0]["slots"]
        n = len(d["views"][0]["options"])
        for x,y in zip(a["cases"],b["cases"],strict=True):
            assert all(x[k]==y[k] for k in ("image","visual","repair"))
            for r,t in zip(roles,x["layouts"]["early"],strict=True):
                assert [r[k] for k in ("template","cut","stop","pre")]==[t["template"],t["cuts"]["stem"],
                                                                        t["cuts"]["body"],t["prefix"]]
                assert all(len(u)==len(set(u))==n and min(u)>=r["cut"] and max(u)<r["pre"]
                           for u in r["positions"].values())
            for p in BUDGETS:
                for k in ("body","stem","open"):
                    name = p+"."+k
                    assert x["arms"][name]==y["arms"][name]
                for k in MODES:
                    assert all(y["arms"][p+"."+k][s]==y["arms"][p+".open"][s] for s in ("selected","content"))
        obs = {}
        for u in BUDGETS:
            for k in MODES:
                key = u+"."+k
                z = contrast(d,b,key,h["tokens"])
                dist = [r["arms"][key]["distance"] for r in b["cases"]]
                z["distance"] = np.mean(dist)
                z["identical"] = sum(t==0 for t in dist)
                obs[u,k] = z
        clean = all(z["bare"] for r in roles for z in r["roles"])
        distinct = all(z["end"]!=z["begin"] for r in roles for z in r["roles"])
        out.append((d,obs,clean,distinct))
    return out,h["model"]


def main():
    ids = parents()[:int(sys.argv[1])]
    data,model = collect(ids)
    scores,comparisons,metrics = [],[],[]
    for group in ("all","normal","abnormal","bare","multiple"):
        g = [(d,o) for d,o,clean,multi in data if group in ("all",
               "normal" if d["task"] in ("analysis","object") else "abnormal",
               "bare" if clean else "", "multiple" if multi else "")]
        if not g:
            continue
        ix = bootstrap([d["task"] for d,o in g])
        for b in BUDGETS:
            for m in MODES:
                records = [v[b,m] for d,v in g]
                result = sum_rows(records)
                result["distance"] /= len(records)
                scores.append(dict(model=model,group=group,budget=b,mode=m,n=len(g),**result))
                if group=="all":
                    metrics.append(metric("mmad.visual_priming."+b,"mmad",model+"."+m,
                                          "response",result["evidence"],"logit","reading.csv"))
            for a,c in (("end","label"),("newline","label"),("end","begin"),("newline","end"),
                        ("newline","bridge"),("newline","body"),("bridge","stem"),("end","stem")):
                for m in ("evidence","hits","four","sepboth","distance"):
                    f = np.mean if m in ("evidence","distance") else np.sum
                    diff = np.array([z[b,a][m]-z[b,c][m] for d,z in g])
                    lo,hi = np.percentile(f(diff[ix],1),[2.5,97.5])
                    comparisons.append(dict(model=model,group=group,budget=b,n=len(g),left=a,right=c,
                                       measure=m,delta=f(diff),lo=lo,hi=hi,up=(diff>0).sum(),down=(diff<0).sum()))
    table("reading.csv",scores)
    table("comparisons.csv",comparisons)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=ids,model=model,n=len(data),seed=2481,bootstrap=4096))


if __name__=="__main__":
    main()
