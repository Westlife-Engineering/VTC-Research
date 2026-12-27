"""MX01. Predict untouched masks and the previously realized seven-cell interventions."""
from collections import defaultdict
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from multitask.grade import bootstrap
from responsefield.estimate import center,checked,cosine,N,HOLD,prob,relative,strength,top
from responsefield.reapply import TASKS,ROUTES,labels
from responsefield.score import outputs
from scorecard import dump_metrics,metric,parents,read,table

METHODS = ("fit","query","middle","normal","mean_ends","simpson","zero","own_mean","norm","signal","contrast")
DIRECTION = METHODS[:6]


def methods(row,true):
    a,m,b = [np.asarray(row[k]["diff"]) for k in ("query","middle","normal")]
    assert a.shape==b.shape==m.shape==true.shape
    vec = dict(fit=true,query=a,middle=m,normal=b,mean_ends=(a+b)/2,simpson=(a+4*m+b)/6)
    q = row["query"]
    proxies = dict(zero=q["zero"],own_mean=q["own_mean"],norm=q["norm"],
                   signal=np.asarray(q["signal"])[:,None],contrast=np.asarray(q["contrast"])[:,None])
    return {**vec,**{k:np.array(v) for k,v in proxies.items()}}


def join(inputs):
    base,actual,*raw = inputs
    rows,model = checked(read(base)["inputs"])
    groups = {r["id"]:(r,d,x,t) for r,d,x,t in rows}
    mr = read(actual)
    assert mr["inputs"][0]==base and mr["model"]==model
    realized = {v["id"]:v for v in read_jsonl(parent_file(mr["inputs"][2],"reapply.jsonl"))}
    results,audit = [],[]
    for rid in raw:
        h = read(rid)
        obs = read_jsonl(parent_file(rid,"different.jsonl"))
        assert h["model"]==model and h["n"]==len(obs)
        for v in obs:
            expired()
            uid = v["id"]
            r,d,x,t = groups.pop(uid)
            assert all(v[k]==d[k] for k in ("template","questions","image","normal","query","source","positions"))
            assert len(v["fields"])==len(r["questions"])==len(t) and list(t)==labels(r)
            for src in ("query","normal"):
                obs0 = np.array([a[src]["endpoint"] for a in v["fields"]])
                err = abs(obs0-d["base"][src]["scores"])
                assert err.shape==(5,5) and err.max()<=.125
                audit.append((src,err))
            results.append((r,x,t,v["fields"],realized[uid],h["tokens"]))
    assert not groups
    checks = []
    for src in ("query","normal"):
        e = np.concatenate([v for k,v in audit if k==src])
        checks.append(dict(model=model,endpoint=src,n=len(e),exact=(e==0).all(1).sum(),
                           mean=e.mean(),maximum=e.max()))
    return results,model,checks


def summarize(group):
    return {k:np.mean([v[k] for v in group]) for k in group[0]}


def aggregate(data,model):
    quality,access,extension = [],[],[]
    for r,x,t,fields,actual,tokens in data:
        expired()
        for i,task in enumerate(t):
            row = t[task]
            coeff = row["b"]
            designs = methods(fields[i],coeff)
            y,z = row["y"][N:],x[N:]
            assert len(y)==HOLD and y.shape[1]==coeff.shape[1]
            p0 = prob(strength(coeff))
            for name,m in designs.items():
                p = prob(strength(m))
                pick = top(p)
                restricted = relative(z[:,pick]@coeff[pick],y)
                out = dict(held=restricted,energy=p0[pick].sum(),overlap=len(set(pick)&set(top(p0))),
                           peak=int(p.argmax()==p0.argmax()),sim=cosine(p,p0),maxfrac=p.max(),
                           effective=1/(p@p))
                access.append((task,name,out))
                if name in DIRECTION:
                    pred = z@m
                    quality.append((task,name,dict(mask=relative(pred,y),pos=int(relative(pred,y)>0),
                                    cosine=cosine(pred,y),scale=np.linalg.norm(pred)/max(np.linalg.norm(y),1.e-12),
                                    estimated=relative(z[:,pick]@m[pick],y),coeff=cosine(m,coeff),
                                    base=cosine(m.sum(0),row["all_diff"]))))
            for guide in ("own","shared","oracle_box","random"):
                select = actual["arms"][guide]["selected"][i]
                u,_ = outputs(r["questions"][i],actual,i,guide,row,tokens)
                for name in DIRECTION:
                    pred = designs[name][select].sum(0)
                    extension.append((guide,name,pred,u))
    out = []
    for name in DIRECTION:
        for guide in ("own","shared","oracle_box","random"):
            v = [(p,u) for g,n,p,u in extension if guide==g and n==name]
            for mode in ("average","short","add","drop"):
                z = np.concatenate([p/np.sqrt(len(p)) for p,u in v])
                y = np.concatenate([u[mode]["score"]/np.sqrt(len(p)) for p,u in v])
                out.append(dict(model=model,method=name,guide=guide,mode=mode,n=len(v),
                                fidelity=relative(z,y),cosine=cosine(z,y),ratio=np.linalg.norm(z)/np.linalg.norm(y)))
    def average(data,names):
        rows = []
        for task in ("all",*TASKS):
            for name in names:
                values = [v for t,a,v in data if (t==task or task=="all") and a==name]
                rows.append(dict(model=model,task=task,method=name,n=len(values),**summarize(values)))
        return rows
    return average(quality,DIRECTION),average(access,METHODS),out


def main():
    args = parents()[:int(sys.argv[1])]
    data,model,checks = join(args)
    quality,access,real = aggregate(data,model)
    table("estimate.csv",quality)
    table("selection.csv",access)
    table("external.csv",real)
    table("endpoints.csv",checks)
    dump_metrics([metric("mmad.marginal."+z["task"],"mmad",model+"."+z["method"],
                         "mask",z["mask"],"relative","estimate.csv") for z in quality])
    save("summary.json",dict(inputs=args,model=model,n=len(data)))


if __name__=="__main__":
    main()
