"""MX02. When does a local derivative predict a discrete swap?"""
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from responsefield.estimate import N,HOLD,center,cosine,relative,checked
from responsefield.steps import STEPS
from scorecard import dump_metrics,metric,parents,read,table


def predict(gold,obs):
    a = np.linalg.norm(obs)
    b = np.linalg.norm(gold)
    projection = np.sum(obs*gold)/max(a*a,1e-16)
    return dict(relative=relative(obs,gold),cos=cosine(obs,gold),scale=a/max(1.e-12,b),
                scalar=projection,best=relative(obs*max(projection,0),gold),
                amplitude=b/np.sqrt(gold.size),error=np.linalg.norm(gold-obs)/np.sqrt(gold.size))


def audit(rows):
    out = []
    for k in STEPS:
        sel = [d for n,d in rows if n==k]
        out.append(dict(step=k,amplitude=1/k,n=len(sel),mean=np.mean(sel),maximum=np.max(sel)))
    return out


def analyze(inputs):
    ref,mx,*trials = inputs
    rows,model = checked(read(ref)["inputs"])
    assert model=="3B" and read(mx)["model"]==model
    views = {r["id"]:(r,d,x[N:],t) for r,d,x,t in rows}
    gradients = {d["id"]:d for d in read_jsonl(parent_file(mx,"different.jsonl"))}
    data,approx = [],[]
    for rid in trials:
        h = read(rid)
        assert h["model"]==model and h["steps"]==list(STEPS)
        assert h["calls"]==h["n"]*len(STEPS)*HOLD*2
        batch = read_jsonl(parent_file(rid,"curves.jsonl"))
        assert len(batch)==h["n"]
        for c in batch:
            expired()
            r,d,x,t = views.pop(c["id"])
            e = gradients.pop(c["id"])
            assert all(c[u]==d[u]==e[u] for u in ("query","source","image","normal","positions","template","questions"))
            assert d["plan"]==c["plan"]
            assert [z["pair"] for z in c["curves"]["1"]]==d["runs"][N:]
            for k in STEPS:
                g = c["curves"][str(k)]
                approx.extend((k,a["relative"]) for a in g)
                for i,(name,values) in enumerate(t.items()):
                    width = values["b"].shape[1]
                    sc = np.asarray([[p["scores"][i][:width] for p in z["pair"]] for z in g])
                    y = center(sc[:,0]-sc[:,1])
                    assert len(y)==HOLD
                    if k==1:
                        assert np.array_equal(y,values["y"][N:])
                    mid = np.asarray(e["fields"][i]["middle"]["diff"])
                    pred = {"middle":x@mid/k,"fit":x@values["b"]/k,"measured":values["y"][N:]/k}
                    for which,u in pred.items():
                        data.append((k,name,which,y,u))
    assert not views and not gradients
    return data,audit(approx)


def main():
    inputs = parents()[:int(sys.argv[1])]
    data,checks = analyze(inputs)
    results,metrics = [],[]
    for k in STEPS:
        for task in ("all","ad.bad","class","loc","describe","reason"):
            for method in ("middle","fit","measured"):
                g = [(y,u) for p,t,m,y,u in data if p==k and m==method and task in ("all",t)]
                n = len(g)
                assert n==(80 if task=="all" else 16)
                vals = [predict(a,b) for a,b in g]
                merge = lambda vectors:np.concatenate([v.ravel()/np.sqrt(v.size) for v in vectors])
                pooled = predict(merge([a for a,b in g]),merge([b for a,b in g]))
                present = [v for v in vals if v["amplitude"]>0]
                results.append(dict(step=k,method=method,task=task,n=n,zero=n-len(present),
                                   median=np.median([v["relative"] for v in present]),
                                   **{z:np.mean([v[z] for v in present]) for z in vals[0]},
                                   **{"joint_"+z:v for z,v in pooled.items()}))
                if task=="all" and method!="measured":
                    metrics.append(metric("mmad.path","mmad",method+"."+str(k),"pooled",
                                          pooled["relative"],"relative","distance.csv"))
    table("distance.csv",results)
    table("rounding.csv",checks)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=inputs,steps=STEPS,n=len(data),images=16))


if __name__=="__main__":
    main()
