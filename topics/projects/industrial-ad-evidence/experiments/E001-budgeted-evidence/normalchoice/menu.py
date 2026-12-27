"""Lock fixed actions from D27e2's anonymous fit summaries."""
from itertools import combinations
import numpy as np
from common import OUT,parent_file,sha,save,expired
from scorecard import parents,read,table

CAP=12.

def optimize(x,cost,cap):
    n=len(cost)
    ids=np.indices((n,n,n)).reshape(3,-1)
    value=cost[ids].sum(0)
    a=sum(x[k,g] for k,g in enumerate(ids))
    b=sum(x[k+3,g] for k,g in enumerate(ids))
    order=np.argsort(value,kind="stable")
    current=b[order]
    improve=np.r_[True,current[1:]<np.minimum.accumulate(current[:-1])]
    best=order[np.maximum.accumulate(improve*np.arange(len(order)))]
    end=np.searchsorted(value[order],cap*6-value,side="right")-1
    score=np.where(end>=0,a+b[best[end]],np.inf)
    j=score.argmin()
    path=np.r_[ids[:,j],ids[:,best[end[j]]]]
    assert cost[path].mean()<=cap+1.e-12 and np.isclose(score[j],x[np.arange(6),path].sum())
    return path

def stats(train,keys):
    avg=[];cv=[]
    for k in keys:
        z=np.stack([v["views"][k] for v in train])
        assert z.shape[:2]==(6,16) and (z>0).all()
        avg.append(np.log(z.mean(1)).mean(1))
        cv.append(np.log(z.std(1)/z.mean(1)).mean(1))
    return np.stack(avg,1),np.stack(cv,1)

def main():
    source,=parents()
    panels=read(source,"anonymous.json")
    output=[]
    rng=np.random.default_rng(31)
    for n in (2,4,5):
        c=np.linspace(6,20,n)
        for _ in range(5):
            x=rng.normal(size=(6,n))
            pred=optimize(x,c,CAP)
            ids=np.indices((n,)*6).reshape(6,-1)
            y=np.where(c[ids].mean(0)<=CAP,sum(x[i,j] for i,j in enumerate(ids)),np.inf)
            assert abs(x[np.arange(6),pred].sum()-y.min())<1e-10
    for slot,panel in enumerate(panels):
        expired()
        prices=dict(zip(panel["keys"],panel["prices"],strict=True))
        suffix=next(k[3:] for k in prices if k.startswith("280") and "." not in k)
        keys=sorted(k for k in prices if k.endswith(suffix) and "." not in k)
        assert len(keys)==18 and all(k[3:]==suffix for k in keys)
        cost=np.array([prices[k] for k in keys])
        mean,cv=stats(panel["train"],keys)
        high=int(np.flatnonzero((cost+cost[0])*.5<=CAP)[-1])
        mono=int(np.flatnonzero(cost<=CAP)[-1])
        path=optimize(cv,cost,CAP)
        policies={"mono":np.full(6,mono),"multi":path}
        for i,j in combinations(range(len(keys)),2):
            for method,x in (("cv",cv),("mean",-mean)):
                ranking=np.argsort(np.argsort(x[:,j]-x[:,i],kind="stable"))
                choice=np.where(ranking<3,j,i)
                policies[f"{i}_{j}_{method}"]=choice
                if i==0 and j==high:
                    policies[method]=choice
                    policies[method+"Reverse"]=np.where(ranking<3,i,j)
        output.append(dict(keys=keys,prices=cost.tolist(),high=high,slot=slot,
            policies={k:v.tolist() for k,v in policies.items()}))
    save("menu.json",output)
    save("summary.json",dict(source=source,allocation=sha((OUT/"menu.json").read_bytes()),
        cap=CAP,choice="3x280 + 3x largest feasible input. CV, inverse-mean, opposite, fixed and all-scale global choices."))
if __name__=="__main__":
    main()
