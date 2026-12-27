"""MR02. Seven-row interventions, first-order predictions and generated retention."""
from collections import defaultdict
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from multitask.grade import bootstrap,item
from multitask.vqa import ABC
from responsefield.estimate import center,checked,cosine,prob,relative,top
from responsefield.reapply import ARMS,K,ROUTES,SEED,TASKS,choices,labels,load_fields
from scorecard import dump_metrics,metric,parents,read,table


def join(inputs):
    current,other,run = inputs
    h = read(run)
    assert h["fields"]==[current,other] and h["seed"]==SEED and h["k"]==K and h["cap"]==8
    assert h["calls"]==h["n"]*(len(ARMS)*len(ROUTES)+2)
    authority = read(current)["inputs"]
    rows,model = checked(authority)
    assert h["model"]==model and read(other)["model"]!=model
    orig = {d["id"]:d for k in read(authority[0])["inputs"][1:] for d in read_jsonl(parent_file(k,"exchange.jsonl"))}
    by_id = {r["id"]:(r,d,t) for r,d,x,t in rows}
    fields = [load_fields(k) for k in h["fields"]]
    raw = read_jsonl(parent_file(run,"reapply.jsonl"))
    assert len(raw)==len(rows)==h["n"]
    groups = []
    for row in raw:
        expired()
        uid = row["id"]
        r,d,t = by_id.pop(uid)
        assert all(row[k]==d[k] for k in ("id","query","source","positions","image","normal","questions","template"))
        assert labels(r)==list(t)
        for key in ("query","normal"):
            assert row["base"][key]==orig[uid]["arms"]["mean."+key]["answers"]
        gen = choices(r,*fields)
        for name,sel in gen.items():
            values = row["arms"][name]
            assert values["selected"]==sel.tolist()
            for a in ARMS:
                shape = np.array(row["positions"])
                if a in ("short","control"):
                    shape = shape[sel]
                assert values[a]["coords"]==shape.tolist()
                assert len(values[a]["answers"])==len(t)
        groups.append((r,row,t,fields[0][uid][1]))
    return groups,model,h["tokens"]


def outputs(q,src,i,name,obs,tokens):
    n = len(q["options"])
    target = ABC.index(q["answer"])
    values = src["arms"][name]
    idx = np.asarray(values["selected"][i])
    answers = {**{k:v[i] for k,v in src["base"].items()},
               **{k:values[k]["answers"][i] for k in ARMS}}
    grades = {k:item(q,v,tokens) for k,v in answers.items()}
    y = {k:center(np.array(v["scores"][:n])) for k,v in answers.items()}
    pred = obs["b"][idx].sum(0)
    nominal = y["query"]-y["normal"]
    a = y["add"]-y["normal"]
    b = y["query"]-y["drop"]
    c = y["short"]-y["control"]
    assert np.allclose(nominal,obs["all_diff"],atol=1e-10)
    diffs = dict(add=a,drop=b,average=.5*(a+b),short=c,pred=pred)
    data = {k:dict(score=v,ref=nominal,pred=pred,align=cosine(v,nominal),
                   direct=nominal[target]*n/(n-1),gold=v[target]*n/(n-1),n=n,
                   query=y["query"],normal=y["normal"]) for k,v in diffs.items()}
    return data,grades


def vector(rows,k):
    # Give each question one unit in the squared norm before pooling.
    return np.concatenate([r[k]/np.sqrt(r["n"]) for r in rows])


def report(data):
    obs,base,pred = [vector(data,k) for k in ("score","ref","pred")]
    den = max((base@base),1.e-12)
    return dict(n=len(data),cos=cosine(obs,base),mean_cos=np.mean([v["align"] for v in data]),
                rel=relative(obs,base),size=np.linalg.norm(obs)/np.sqrt(den),
                projection=(obs@base)/den,same=np.mean([v["gold"]*v["direct"]>0 for v in data]),
                fidelity=relative(pred,obs),pred_cos=cosine(pred,obs),
                direct=np.mean([v["direct"] for v in data]),gold=np.mean([v["gold"] for v in data]))


def answer(data,k):
    a,b,c = [[v[z] for v in data] for z in (k,"query","normal")]
    hit,base,norm = [np.array([v["hit"] for v in values],bool) for values in (a,b,c)]
    return dict(n=len(a),correct=hit.sum(),gain=(hit&~base).sum(),loss=(base&~hit).sum(),
                held=(hit&base&~norm).sum(),possible=(base&~norm).sum(),
                stable=sum(x["resp"]==y["resp"] for x,y in zip(a,b)),
                valid=sum(x["valid"] for x in a),limit=sum(x["limit"] for x in a))


def interval(entries,groups,arm,ref):
    boot = bootstrap(groups)
    def byrow(name,field="score"):
        return [[v for i,t,v in entries[name] if i==j] for j in range(len(groups))]
    a,b = byrow(arm),byrow(ref)
    assert all(len(u)==len(v)==len(TASKS) for u,v in zip(a,b))
    def norm(g):
        return np.array([np.sum((vector(z,"score")-vector(z,"ref"))**2) for z in g])
    num = norm(b)-norm(a)
    den = np.array([np.sum(vector(z,"ref")**2) for z in a])
    lo,hi = np.percentile(num[boot].sum(1)/np.maximum(den[boot].sum(1),1.e-12),[2.5,97.5])
    return dict(delta=num.sum()/den.sum(),lo=lo,hi=hi,up=(num>0).sum(),down=(num<0).sum())


def main():
    inputs = parents()[:int(sys.argv[1])]
    groups,model,tokens = join(inputs)
    records = []
    sets = []
    for i,(r,d,obs,w) in enumerate(groups):
        for name in ROUTES:
            s = np.asarray(d["arms"][name]["selected"])
            b = prob(w["oracle_box"])
            sets.append((name,dict(union=len(set(s.ravel())),box=float(b[s].sum(1).mean()),
                                   own=np.mean([len(set(x)&set(top(w[t]))) for x,t in zip(s,obs)]))))
            for j,(t,v) in enumerate(obs.items()):
                q = r["questions"][j]
                a,g = outputs(q,d,j,name,v,tokens)
                records.append((i,t,name,a,g))
    outcome,generated,cost,paired,metrics = [],[],[],[],[]
    for mode in ("add","drop","average","short","pred"):
        expired()
        entries = {name:[(i,t,a[mode]) for i,t,k,a,g in records if k==name] for name in ROUTES}
        for ref in ("shared","loo","transfer","b16","oracle_box","random"):
            delta = interval(entries,[r["source"] for r,_,_,_ in groups],"own",ref)
            paired.append(dict(model=model,mode=mode,guide="own",control=ref,**delta))
        for t in ("all",*TASKS):
            for name in ROUTES:
                data = [v for i,z,v in entries[name] if t in ("all",z)]
                m = report(data)
                outcome.append(dict(model=model,task=t,guide=name,mode=mode,**m))
                if t=="all":
                    metrics.append(metric("mmad.reapply."+mode,"mmad",model+"."+name,
                                          "relative",m["rel"],"relative","outcome.csv"))
    for name in ROUTES:
        z = [v for k,v in sets if k==name]
        cost.append(dict(model=model,guide=name,n=len(z),**{k:np.mean([v[k] for v in z]) for k in z[0]}))
        for t in ("all",*TASKS):
            data = [g for i,task,k,a,g in records if k==name and t in ("all",task)]
            for a in ("query","normal",*ARMS):
                generated.append(dict(model=model,task=t,guide=name,mode=a,**answer(data,a)))
    table("outcome.csv",outcome)
    table("paired.csv",paired)
    table("generated.csv",generated)
    table("usage.csv",cost)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=inputs,model=model,n=len(groups),seed=2481,bootstrap=4096,k=K))


if __name__=="__main__":
    main()
