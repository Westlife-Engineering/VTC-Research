"""MR01. First-order terms, held-out prediction and cross-task saliency transfer."""
from itertools import combinations
import json
import sys

import numpy as np

from common import OUT,expired,parent_file,read_jsonl,save,sha
from multitask.exchange_score import join,TASKS
from multitask.panel import panel
from multitask.regions import areas
from multitask.release import BOX,load
from multitask.vqa import ABC
from responsefield.probe import design,N,HOLD,SEED
from scorecard import dump_metrics,metric,parents,read,table

K = 7


def center(x):
    return x-x.mean(-1,keepdims=True)


def fit(x,y):
    assert x.shape==(N+HOLD,49) and y.shape[0]==N+HOLD
    assert np.array_equal(x[:N].T@x[:N],np.eye(49)*N)
    return x[:N].astype(float).T@y[:N]/N


def top(v,k=K):
    assert len(v)==49
    return np.sort(np.argsort(-v,kind="stable")[:k])


def strength(b):
    return np.mean(b*b,axis=-1)


def prob(p):
    return p/p.sum() if p.sum()>0 else np.ones_like(p)/len(p)


def cosine(x,y):
    num = np.dot(x.ravel(),y.ravel())
    den = np.linalg.norm(x)*np.linalg.norm(y)
    return num/den if den>0 else 0.


def relative(x,y):
    return 1-float(np.sum((x-y)**2))/max(float(np.sum(y**2)),1.e-12)


def profiles(record,r,x):
    out = {}
    for i,q in enumerate(r["questions"]):
        n = len(q["options"])
        t = ABC.index(q["answer"])
        pair = np.array([[item["scores"][i][:n] for item in v] for v in record["runs"]])
        diff = center(pair[:,0]-pair[:,1])
        base = np.array([record["base"][k]["scores"][i][:n] for k in ("query","normal")])
        full = center(base[0]-base[1])
        assert np.isfinite(pair).all() and len(pair)==len(x)
        coeff = fit(x,diff)
        gold = coeff[:,t]*n/(n-1)
        out[q["id"]] = dict(y=diff,all_diff=full,b=coeff,signed=gold,weight=strength(coeff))
    return out


def checked(inputs):
    original = read(inputs[0])["inputs"]
    data,model,skips = join(original)
    gold = {r["id"]:(r,list(obs)) for r,g,obs in data}
    controls = {d["id"]:d for rid in original[1:] for d in read_jsonl(parent_file(rid,"exchange.jsonl"))}
    seen = set()
    recs = []
    for run in inputs[1:]:
        h = read(run)
        assert h["model"]==model and h["seed"]==SEED and h["hold"]==HOLD and h["pairs"]==N
        assert h["calls"]==(2+2*(N+HOLD))*h["n"]
        jobs = [r for r in panel(h["panel"],"pilot",h["src"]) if r["status"]=="abnormal"]
        records = read_jsonl(parent_file(run,"random.jsonl"))
        assert len(jobs)==len(records)==h["n"]
        for row,d in zip(jobs,records,strict=True):
            r,labels = gold[d["id"]]
            assert row==r and r["id"] not in seen and set(labels)==set(TASKS)
            seen.add(r["id"])
            z = controls[r["id"]]
            assert all(d[k]==z[k] for k in ("questions","template","image","normal"))
            for label,key in (("query","query"),("normal","source")):
                original_ = z["arms"]["mean."+label]
                base = d["base"][label]
                assert d[key]==original_["content"] and d["positions"]==original_["selected"]
                assert base["top"]==[a["tokens"][0] for a in original_["answers"]]
                assert base["scores"]==[a["scores"] for a in original_["answers"]]
            x = design(r["id"],h["rep"])
            assert sha(x.tobytes())==d["plan"]
            u = profiles(d,r,x)
            obs = {name:u[q["id"]] for q,name in zip(r["questions"],labels,strict=True)}
            recs.append((r,d,x,obs))
    return recs,model


def predictors(obs,d,box):
    # 'oracle_box' is a spatial diagnostic. No answer enters a top-k rule.
    p = {k:prob(v["weight"]) for k,v in obs.items()}
    idx = np.arange(196).reshape(7,2,7,2).transpose(0,2,1,3).reshape(49,4)
    q = np.asarray(d["values"])
    base = np.asarray(areas(box),float)
    return {**p,"shared":np.mean([p[t] for t in TASKS],0),"b16":q[idx].max(1),
            "oracle_box":base}


def pack_metrics(xs):
    keys = list(xs[0])
    return {k:np.mean([v[k] for v in xs]) for k in keys}


def explore(records,model):
    boxes = load("mmad_bbox.json",BOX)
    routes,quality,match,fields = [],[],[],[]
    for r,d,x,obs in records:
        expired()
        p = predictors(obs,d,boxes[r["id"]])
        b = prob(p["oracle_box"])
        h = x[N:]
        fields.append(dict(id=r["id"],plan=d["plan"],selected={k:top(v).tolist() for k,v in p.items()},
                           weights={k:v.tolist() for k,v in p.items()},signed={k:o["signed"].tolist() for k,o in obs.items()},
                           coef={k:o["b"].tolist() for k,o in obs.items()}))
        for t,v in obs.items():
            coeff = v["b"]
            y = v["y"][N:]
            z = h@coeff
            weight = p[t]
            quality.append((t,dict(train=relative(x[:N]@coeff,v["y"][:N]),
                test=relative(z,y),positive=relative(z,y)>0,test_cos=cosine(z,y),
                point=cosine(coeff.sum(0),v["all_diff"]),length=np.linalg.norm(v["all_diff"]),
                spread=np.sqrt(strength(y).mean()),peak=weight.max(),seven=weight[top(weight)].sum(),
                effective=1./np.sum(weight**2),box_overlap=np.minimum(b,weight).sum(),
                frac_box=weight[b>0].sum(),box_cells=(b>0).sum())))
            others = [p[a] for a in TASKS if a!=t]
            for name,values in {**p,"loo":np.mean(others,0)}.items():
                target = top(values)
                pred = h[:,target]@coeff[target]
                routes.append(((t,name),dict(held=relative(pred,y),cosine=cosine(pred,y),
                     energy=weight[target].sum(),box=b[target].sum(),
                     common=len(set(target)&set(top(weight))),full=relative(z,y))))
        for a,c in combinations(TASKS,2):
            u,w = p[a],p[c]
            su,sw = obs[a]["signed"],obs[c]["signed"]
            match.append(((a,c),dict(cosine=cosine(u,w),shared=np.minimum(u,w).sum(),
                    signed=cosine(su,sw),abs_signed=cosine(abs(su),abs(sw)),
                    intersection=len(set(top(u))&set(top(w))),peak=int(u.argmax()==w.argmax()))))
    with (OUT/"fields.jsonl").open("x") as f:
        for row in fields:
            print(json.dumps(row,separators=(",",":"),allow_nan=False),file=f)
    meta = dict(model=model,images=len(records))
    qs,rs,ms = [],[],[]
    for task in TASKS:
        vals = [row for t,row in quality if t==task]
        qs.append(dict(**meta,task=task,**pack_metrics(vals),median=np.median([v["test"] for v in vals])))
        for src in (*TASKS,"shared","b16","oracle_box","loo"):
            group = [v for k,v in routes if k==(task,src)]
            rs.append(dict(**meta,task=task,selected_by=src,**pack_metrics(group)))
    for a,b in combinations(TASKS,2):
        ms.append(dict(**meta,first=a,second=b,**pack_metrics([v for k,v in match if k==(a,b)])))
    return qs,rs,ms


def main():
    inputs = parents()[:int(sys.argv[1])]
    records,model = checked(inputs)
    qs,rs,ms = explore(records,model)
    table("quality.csv",qs)
    table("selection.csv",rs)
    table("alignment.csv",ms)
    dump_metrics([metric("mmad.responsefield","mmad",model+"."+r["task"],"test",
                         r["test"],"relative","quality.csv") for r in qs])
    save("summary.json",dict(inputs=inputs,n=len(records),model=model,n_train=N,n_test=HOLD,k=K,seed=SEED))


if __name__=="__main__":
    main()
