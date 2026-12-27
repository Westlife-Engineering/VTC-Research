"""MR01b. Is the same question closer across models than other questions on the same image?"""
from itertools import product
import sys

import numpy as np

from common import expired,parent_file,read_jsonl,save
from multitask.exchange_score import TASKS
from multitask.grade import bootstrap
from responsefield.estimate import checked,cosine,N,prob,relative,strength,top
from scorecard import dump_metrics,metric,parents,read,table


def pair(u,v):
    a,b = [prob(t["weight"]) for t in (u,v)]
    return dict(strength=cosine(a,b),overlap=np.minimum(a,b).sum(),
                signed=cosine(u["signed"],v["signed"]),
                top7=len(set(top(a))&set(top(b))),
                retain=a[top(b)].sum(),peak=int(np.argmax(a)==np.argmax(b)))


def compare(rows,ref):
    ix = bootstrap([r["source"] for r,_,_,_ in rows])
    groups = []
    detail = []
    for t in TASKS:
        expired()
        metric_rows = []
        for i,(r,d,x,obs) in enumerate(rows):
            rr,g,y,v = ref[i]
            assert r==rr and d["plan"]==g["plan"] and np.array_equal(x,y)
            u = obs[t]
            seen = []
            for tt in TASKS:
                vals = pair(u,v[tt])
                idx = top(v[tt]["weight"])
                vals["held"] = relative(x[N:,idx]@u["b"][idx],u["y"][N:])
                metric_rows.append((tt,vals))
                if tt!=t:
                    seen.append(vals)
                else:
                    same = vals
            other = [pair(u,z[t]) for j,(row,_,_,z) in enumerate(ref)
                     if i!=j and row["source"]==r["source"]]
            assert len(other)==3
            within = [pair(u,obs[tt]) for tt in TASKS if tt!=t]
            controls = dict(other_task=seen,other_image=other,own_model_other_task=within)
            for mode,vals in controls.items():
                for name in vals[0]:
                    groups.append((i,t,mode,name,same[name],np.mean([z[name] for z in vals])))
        for tt in TASKS:
            hits = [v for k,v in metric_rows if k==tt]
            detail.append(dict(task=t,guide=tt,images=len(hits),
                               **{k:np.mean([z[k] for z in hits]) for k in hits[0]}))
    cross = []
    for t in ("all",*TASKS):
        for mode,name in sorted({(m,n) for _,_,m,n,*v in groups}):
            items = [(i,a,b) for i,task,m,n,a,b in groups
                     if (t=="all" or t==task) and m==mode and n==name]
            means = np.asarray([np.mean([(a,b) for j,a,b in items if j==i],0) for i in range(len(rows))])
            x,y = means.T
            low,high = np.percentile((x-y)[ix].mean(1),[2.5,97.5])
            cross.append(dict(task=t,control=mode,measure=name,images=len(x),matched=x.mean(),baseline=y.mean(),
                              delta=(x-y).mean(),low=low,high=high))
    return detail,cross


def main():
    ids = parents()[:int(sys.argv[1])]
    sides = [checked(read(k)["inputs"]) for k in ids]
    assert [v for x,v in sides]==["3B","7B"]
    det,comp,metrics = [],[],[]
    for (q,model),(ref,other) in (sides,sides[::-1]):
        d,c = compare(q,ref)
        det.extend(dict(model=model,**v) for v in d)
        comp.extend(dict(model=model,**v) for v in c)
        for v in c:
            if v["task"]=="all" and v["control"]=="other_task":
                metrics.append(metric("mmad.map.cross","mmad",model,v["measure"],v["delta"],"delta","specific.csv"))
    table("cross.csv",det)
    table("specific.csv",comp)
    dump_metrics(metrics)
    save("summary.json",dict(inputs=ids,n=len(sides[0][0]),bootstrap=4096,seed=2481))


if __name__=="__main__":
    main()
