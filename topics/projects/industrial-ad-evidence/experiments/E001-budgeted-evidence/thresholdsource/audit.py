"""D70a post hoc: fix the aperture and replace the normal population in exact steps."""
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from common import OUT,EXPAND,expired,parent_file,save
from contrast.score import P
from thresholdsource.prepare import ARMS, PAIRS, RULES
from scorecard import parents,read,table


@lru_cache(None)
def law(n,m):
    # tabulate P(0), P(1) for all blocking counts and source sizes
    return hypergeom.pmf(np.arange(2)[:,None,None],n,np.arange(n+1)[None,:,None],np.arange(m+1)[None,None,:])


def curve(train,test,x,normal,m,r):
    n=len(test)
    k=(train[:,None]>=x).sum(0)
    j=(test[:,None]>=x).sum(0)-normal
    u=law(len(train),m)[:,k,::-1]
    v=np.empty_like(u)
    v[:,~normal]=law(n,m)[:,j[~normal]]
    v[:,normal]=law(n-1,m)[:,j[normal]]
    return u[0]*v[0]+(r==2)*(u[1]*v[0]+u[0]*v[1])


def main():
    lever,result,base=parents()[:3]
    influence=pd.read_csv(parent_file(lever,"influence.csv"))
    data={}
    checks=0;dist=[];rows=[]
    labels=list(ARMS)
    for p in P:
        expired()
        meta=read(base,p+".json")
        with np.load(parent_file(base,p+".npz")) as f:
            scores,areas,normal,tiny=[f[k] for k in ("scores","quality","normal","tiny")]
        n=len(tiny)
        with np.load(parent_file(result,p+".npz")) as prior:
            for rule,(m,r) in RULES.items():
                if normal.sum()<=m:
                    continue
                for j,arm in enumerate(labels):
                    total=0
                    for fold in range(8):
                        s=scores[fold,j]
                        dev=s[:n]
                        a=curve(s[-56:],dev[normal],dev,normal,m,r)
                        np.testing.assert_allclose(a[:,[0,-1]].T,
                            np.stack([prior[rule+"."+src][fold,j] for src in ("train","test")]),atol=2.e-13,rtol=0)
                        checks+=2*n
                        total=total+a.T@np.stack([areas[fold,j,:,1],tiny,normal,~normal],1)/8
                    data[p,rule,arm]=total
            for row in influence[influence["product"]==p].itertuples():
                m,r=RULES[row.rule]
                ids=meta["members"] if row.source=="train" else np.asarray(meta["dev"])[normal].tolist()
                idx=ids.index(row.id)
                diffs=np.zeros(2)
                for fold in range(8):
                    if row.source=="train" and idx//8==fold:
                        continue
                    rem=idx-8 if row.source=="train" and idx//8>fold else idx
                    for k,arm in enumerate((row.arm,row.ref)):
                        j=labels.index(arm)
                        s=scores[fold,j]
                        dev=s[:n]
                        pool=s[-56:] if row.source=="train" else dev[normal]
                        pool=np.delete(pool,rem)
                        pr=hypergeom.cdf(r-1,len(pool),(pool[:,None]>=dev[tiny]).sum(0),m)
                        diffs[k]+=(pr-prior[row.rule+"."+row.source][fold,j,tiny])@areas[fold,j,tiny,1]/8
                err=np.max(np.abs(diffs-[row.arm_change,row.ref_change]))
                assert err<1.e-11
                dist.append(dict(scope=row.scope,rule=row.rule,source=row.source,arm=row.arm,ref=row.ref,product=p,
                                 check_max=err,change_a=diffs[0],change_b=diffs[1]))
    assert len(dist)==len(influence)
    for rule,prods in (("R30",EXPAND),("R30c",EXPAND),("M14",P),("M14",EXPAND)):
        for arm in labels:
            vals=sum(data[p,rule,arm] for p in prods)
            for h,(half,micro,fp,tp) in enumerate(vals):
                rows.append(dict(scope=len(prods),rule=rule,arm=arm,h=h,half=half,micro=micro,fp=fp,tp=tp))
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"hybrid.csv",index=False)
    table("extremes.csv",dist)
    compact=[]
    for (scope,rule),d in frame.groupby(["scope","rule"]):
        for arm,ref in PAIRS:
            difference=d[d.arm==arm].set_index("h").half-d[d.arm==ref].set_index("h").half
            a=difference.to_numpy()
            compact.append(dict(scope=scope,rule=rule,arm=arm,ref=ref,train=a[0],first=a[1],
                middle=a[len(a)//2],last=a[-2],test=a[-1],minimum=a.min(),maximum=a.max(),
                increasing=(np.diff(a)>1.e-10).sum(),decreasing=(np.diff(a)<-1.e-10).sum()))
    table("replacement.csv",compact)
    save("summary.json",dict(inputs=parents(),endpoint_checks=checks,extremes=len(dist),rows=len(rows)))


if __name__=="__main__":
    main()
