"""Z07. Independent scalar-area regression without any manifest or mask input."""
from bisect import bisect_right
from itertools import accumulate
from math import fsum
import numpy as np
from common import save,parent_file,expired
from scorecard import parents,read,table,dump_metrics,metric


def widths(d):
    assert len(d)==256 and min(d)>0 and abs(fsum(d)-256)<1e-9
    knots=list(accumulate(d,initial=0.))
    edges=[0.]
    for i in range(1,14):
        target=256*i/14
        k=bisect_right(knots,target)-1
        edges.append((k+(target-knots[k])/d[k])/256)
    edges.append(1.)
    return [b-a for a,b in zip(edges,edges[1:])]


def evaluate(x,g):
    h,w=map(widths,g)
    area=[dy*dx for dy in h for dx in w]
    assert min(area)>0 and abs(fsum(area)-1.)<1e-12
    avg=[];two=[]
    for row in x.tolist():
        order=sorted(range(196),key=row.__getitem__,reverse=True)
        two.append((row[order[0]]+row[order[1]])*.5)
        terms=[];remaining=.01
        for idx in order:
            take=min(remaining,area[idx])
            terms.append(row[idx]*take)
            remaining-=take
            if remaining==0:
                break
        assert remaining==0
        avg.append(fsum(terms)/.01)
    return avg,two


def main():
    geom,a,b,original=parents()
    grids=read(geom,"grid.json")
    frozen={}
    for run in [a,b]:
        cfg=read(run)
        assert cfg["geometry"]==geom and cfg["layers"]==[16,20,23]
        for p,index in cfg["index"].items():
            expired()
            fname=f'{cfg["model"]}-{p}.json'
            assert fname not in frozen
            ids=index["ids"]
            scores={}
            for arm,name in index["maps"].items():
                data=np.load(parent_file(run,name),allow_pickle=False)
                assert data.shape==(len(ids),3,196) and np.isfinite(data).all()
                for i,depth in enumerate(cfg["layers"]):
                    scores[f"{depth}.area.{arm}"],scores[f"{depth}.top2.{arm}"]=evaluate(data[:,i],grids[p][arm])
            assert len(scores)==36
            save(fname,dict(ids=ids,scores=scores))
            frozen[fname]=(cfg["model"],p,ids,scores)
    assert len(frozen)==12
    checks=[]
    for name,(model,p,ids,scores) in frozen.items():
        prior=read(original,name)
        assert ids==prior["ids"] and scores.keys()==prior["scores"].keys()
        for k,v in scores.items():
            x=np.array(v)
            y=np.array(prior["scores"][k])
            flips=np.sum((x[16:]>x[:16].max())!=(y[16:]>y[:16].max()))
            checks.append(dict(model=model,product=p,arm=k,n=len(x),decisions=len(x)-16,
                               max_error=float(abs(x-y).max()),flips=int(flips)))
    table("z07-check.csv",checks)
    worst=max(r["max_error"] for r in checks)
    changes=sum(r["flips"] for r in checks)
    n=sum(r["n"] for r in checks)
    decisions=sum(r["decisions"] for r in checks)
    print(n,decisions,worst,changes)
    assert n==602*72 and decisions==506*72 and worst<=1e-10 and not changes
    dump_metrics([metric("Z07","six-dev","all","flips",changes,"count","z07-check.csv")])
    save("summary.json",dict(geometry=geom,inputs=[a,b],prior=original,n=n,decisions=decisions,
                             max_error=worst,flips=changes))


if __name__=="__main__":
    main()
