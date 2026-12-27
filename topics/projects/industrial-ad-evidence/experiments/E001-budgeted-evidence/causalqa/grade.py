"""MZ01. Separate question-dependent visual states from changes in answer-letter preference."""
from collections import defaultdict
import sys

import numpy as np

from causalqa.priming import MODES,BUDGETS
from common import expired,parent_file,read_jsonl,save
from identical.freeze import restore
from identical.grade import contrast
from multitask.grade import bootstrap
from scorecard import dump_metrics,metric,parents,read,table


def collect(inputs):
    base = read(inputs[0])
    reference = {x["uid"]:x for r in base["inputs"] for x in read_jsonl(parent_file(r,"cases.jsonl"))}
    data,closures = [],[]
    used = set()
    model = base["model"]
    for rid in inputs[1:]:
        h = read(rid)
        assert h["model"]==model and list(BUDGETS)==h["budgets"] and list(MODES)==h["modes"]
        jobs = restore(h["frozen"],h["part"])
        cases = read_jsonl(parent_file(rid,"causal.jsonl"))
        assert len(jobs)==len(cases)==h["n"]
        for (d,rows),p in zip(jobs,cases,strict=True):
            expired()
            uid = d["uid"]
            assert uid==p["uid"] and uid not in used and len(p["cases"])==2
            used.add(uid)
            original = reference[uid]
            for k,z in zip(p["cases"],original["cases"],strict=True):
                assert all(k[s]==z[s] for s in ("visual","image","repair"))
                assert [t["template"] for t in k["layouts"]["late"]]==z["template"]
                src = k["layouts"]["early"]
                same = src[0]["positions"]==src[1]["positions"]
                for v in k["verify"].values():
                    assert v["equal"] and v["maximum"]==0
                for u in BUDGETS:
                    for m in MODES:
                        arm = k["arms"][u+"."+m]
                        assert all(arm[b]==z["arms"][u][b] for b in ("content","selected"))
                        if m=="after":
                            assert arm["answers"]==z["arms"][u]["answers"]
                        prior = k["arms"][u+".blocked"]
                        err = abs(np.array([a["scores"] for a in arm["answers"]])
                                  -np.array([a["scores"] for a in prior["answers"]]))
                        shift = sum(g["raw"]!=j["raw"] for g,j in zip(arm["answers"],prior["answers"]))
                        length = np.mean([s["prefix"]-s["cuts"][m] if m in s["cuts"] else 0 for s in src])
                        exact = arm["states"][0]==arm["states"][1]
                        if m=="after" or (same and m in ("stem","blocked")):
                            assert exact
                        closures.append((u,m,dict(matched=int(same),equal=int(exact),state=arm["distance"],
                            changed=shift,masked=length,delta=err.mean(),peak=err.max(),
                            round_max=max(max(e["rounding"].values()) for e in src))))
            by = {(b,m):contrast(d,p,b+"."+m,h["tokens"]) for b in BUDGETS for m in MODES}
            data.append((d,by))
    return data,closures,model


def sum_rows(rows):
    means = ("evidence","weak","bias","order_shift","exact_evidence")
    return {k:(np.mean if k in means else sum)([r[k] for r in rows]) for k in rows[0]}


def main():
    ids = parents()[:int(sys.argv[1])]
    data,closures,model = collect(ids)
    scores,paired,states,metrics = [],[],[],[]
    tasks = sorted({d["task"] for d,v in data})
    for b in BUDGETS:
        for m in MODES:
            z = [v for a,n,v in closures if (a,n)==(b,m)]
            h = {k:(np.max if k in ("peak","round_max") else np.sum if k in ("equal","changed","matched")
                     else np.mean)([t[k] for t in z]) for k in z[0]}
            states.append(dict(model=model,budget=b,mode=m,images=len(z),**h))
        for task in ("all","abnormal","normal",*tasks):
            expired()
            group = [(d,v) for d,v in data if task in ("all",d["task"],"normal"
                     if d["task"] in ("analysis","object") else "abnormal")]
            if not group:
                continue
            # Small pilot has four per task. Do not condition away all variability with source strata.
            ix = bootstrap([d["task"] for d,v in group])
            for mode in MODES:
                q = [v[b,mode] for _,v in group]
                result = sum_rows(q)
                scores.append(dict(model=model,task=task,budget=b,mode=mode,n=len(q),**result))
                if task=="all":
                    metrics.append(metric("mmad.before","mmad",model+"."+b+"."+mode,
                                          "response",result["evidence"],"logit","reading.csv"))
            for a,c in (("open","after"),("open","blocked"),("open","body"),("body","stem"),("stem","blocked")):
                for name in ("hits","four","sepboth","robust","evidence","bias","stable"):
                    diff = np.array([z[b,a][name]-z[b,c][name] for d,z in group])
                    f = np.mean if name in ("evidence","bias") else np.sum
                    lo,hi = np.percentile(f(diff[ix],1),[2.5,97.5])
                    paired.append(dict(model=model,task=task,budget=b,left=a,right=c,measure=name,n=len(diff),
                                       delta=f(diff),lo=lo,hi=hi,up=(diff>0).sum(),down=(diff<0).sum()))
    table("reading.csv",scores)
    table("moves.csv",paired)
    table("states.csv",states)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=ids,model=model,n=len(data),seed=2481,bootstrap=4096))


if __name__=="__main__":
    main()
