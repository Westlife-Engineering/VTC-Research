"""D75a post hoc checks: identical targets at several panel sizes and cost bands."""
from itertools import combinations
import numpy as np
import pandas as pd
from common import OUT,expired,parent_file,save
from scorecard import parents,table
from selectioncost.panel import EPS,choose,study,summarize
from selectioncost.prepare import BENCH,DESIGNS,P


def policies(n,i,k):
    if k==n:
        return np.ones((1,n))
    ids=np.array([s for s in combinations(range(n),k) if i not in s])
    use=np.zeros((len(ids),n))
    use[np.arange(len(ids))[:,None],ids]=1
    assert not use[:,i].any()
    return use


def pick(a,den,folds,products):
    counts=np.einsum("if,jp,fpam->ijam",folds,products,a)
    denominator=folds.sum(1)[:,None,None]*(products@den)[None]
    return 100*counts/denominator[:,:,None,:]


def menus(times):
    m=times.loc[BENCH]
    bands={str(i)+"pct":abs(times.mean_ms/m.mean_ms-1)<=i/100 for i in (2,3,4)}
    base=bands["3pct"]
    assert set(times.index[base])==set(DESIGNS)
    bands["orders"]=base&(abs(times.forward_ms/m.forward_ms-1)<=.03)&(abs(times.reverse_ms/m.reverse_ms-1)<=.03)
    for title,f in (("drop_fast","idxmin"),("drop_slow","idxmax")):
        edge=getattr(times.loc[base,"mean_ms"],f)()
        bands[title]=base&(times.index!=edge)
    return bands


def main():
    prep,source,timing=parents()[:3]
    with np.load(parent_file(prep,"panel.npz")) as z:
        den=z["denominators"]
        saved=z["counts"][0]
    cost=pd.read_csv(parent_file(timing,"macro.csv")).set_index("arm")
    options=menus(cost)
    candidates=list(DESIGNS)+[a for a in cost.index[options["4pct"]] if a not in DESIGNS]
    assert len(candidates)==12
    names=[DESIGNS.get(a,a) for a in candidates]
    rates=cost.loc[candidates,"mean_ms"].to_numpy()
    by=pd.read_csv(parent_file(source,"by.csv")).set_index(["fold","product","arm"])
    cube=np.stack([by.loc[(i,p,a),["R30_half2048","R30_fp"]].to_numpy(float)
                   for i in range(8) for p in P for a in candidates]).reshape(8,6,len(candidates),2)
    np.testing.assert_allclose(cube[:,:,:10],saved,atol=1.e-9,rtol=0)
    records=[];decisions=[];summary=[]
    for name,mask in options.items():
        expired()
        use=mask[candidates].to_numpy()
        costs=rates[use]
        values=cube[:,:,use]
        panel=[str(v) for v in np.array(names)[use]]
        assert panel[0]=="M392"
        summary.append(dict(menu=name,arms=len(panel),names="|".join(panel),min_ms=min(costs),max_ms=max(costs)))
        sizes=[(n,f) for n in (1,3,5,6) for f in (1,3,7,8)] if name=="3pct" else [(1,1),(5,7),(6,1)]
        for k,l in sizes:
            for i in range(8):
                for j,p in enumerate(P):
                    a=pick(values,den,policies(8,i,l),policies(6,j,k))
                    target=100*values[i,j]/den[j]
                    for guard in (False,True) if name=="3pct" else (False,):
                        w=choose(a,guard)
                        result=study(a,target,w,costs)
                        stats=summarize(result)
                        records.append(dict(menu=name,products=k,folds=l,guard=guard,target=p,fold=i,
                                           combinations=np.prod(w.shape[:2]),**stats))
                        if name=="3pct" and not guard:
                            for h,arm in enumerate(panel):
                                decisions.append(dict(products=k,folds=l,target=p,fold=i,arm=arm,
                                        freq=w[...,h].mean(),gain=target[h,0]-target[0,0],fp=target[h,1]-target[0,1]))
    table("menus.csv",summary)
    table("targets.csv",records)
    table("votes.csv",decisions)
    row=pd.DataFrame(records)
    key=["menu","products","folds","guard"]
    avg=row.drop(columns=["target","fold"]).groupby(key,sort=False).mean().reset_index()
    for k in ("keep","reverse","tie"):
        avg[k+"_conditional"]=avg[k]/avg.win_mass
    avg.to_csv(OUT/"sizes.csv",index=False)
    save("summary.json",dict(inputs=parents(),records=len(records),nproducts=6,folds=8,menus=summary,
             note="Selection pooled across source. Evaluation fixed on one target and averaged over 48 equally weighted cells."))


if __name__=="__main__":
    main()
