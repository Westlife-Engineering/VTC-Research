"""D75b. Decompose selected outcome into menu frequency and target identity associations."""
from itertools import permutations
import numpy as np
import pandas as pd
from common import parent_file,save,expired
from scorecard import parents,table
from selectioncost.panel import EPS
from selectioncost.prepare import P,SHORT


def breakdown(w,y):
    actual=(w*y).sum(-1).mean()
    overall=y.mean((0,1))
    p=y.mean(1,keepdims=True)-overall
    f=y.mean(0,keepdims=True)-overall
    pf=y-overall-p-f
    parts=[(v*w).sum(-1).mean() for v in (overall,p,f,pf)]
    assert abs(sum(parts)-actual)<1.e-9
    return dict(actual=actual,mix=parts[0],product=parts[1],bank=parts[2],interaction=parts[3])


def permutation(w,y):
    assert w.shape==y.shape
    result=np.einsum("ifa,jfa->ij",w,y)/np.prod(w.shape[:2])
    orders=np.asarray(list(permutations(range(len(y)))))
    return result[np.arange(len(y)),orders].sum(1)


def main():
    tablejob,prep=parents()[:2]
    votes=pd.read_csv(parent_file(tablejob,"votes.csv"))
    target=pd.read_csv(parent_file(tablejob,"targets.csv"))
    with np.load(parent_file(prep,"panel.npz")) as f:
        counts=f["counts"][0]
        denominators=f["denominators"]
    raw=100*counts.transpose(1,0,2,3)/denominators[:,None,None,:]
    absolute=raw-raw[:,:,:1]
    index=pd.MultiIndex.from_product([P,range(8),SHORT],names=["target","fold","arm"])
    test=pd.MultiIndex.from_product([P,range(8)],names=["target","fold"])
    stats=[];nulls=[];items=[];chosen=[]
    for (k,l),v in votes.groupby(["products","folds"]):
        expired()
        v=v.set_index(index.names).loc[index]
        t=target[(target.menu=="3pct")&~target.guard&(target.products==k)&(target.folds==l)]
        t=t.set_index(test.names).loc[test]
        weights=v.freq.to_numpy().reshape(6,8,10)
        np.testing.assert_allclose(weights.sum(-1),1,atol=1.e-12,rtol=0)
        for j,key,z in ((0,"gain","verified"),(1,"fp","fp_verified")):
            group=dict(products=k,folds=l,metric=key)
            y=v[key].to_numpy().reshape(6,8,10)
            np.testing.assert_allclose(y,absolute[...,j],rtol=0,atol=1.e-9)
            observed=(weights*y).sum(-1)
            np.testing.assert_allclose(observed,t[z].to_numpy().reshape(6,8),atol=1.e-9,rtol=0)
            expected=breakdown(weights,y)
            a=observed.mean(1)
            b=observed.mean(0)
            reduced=(a.sum()-a)/5
            left=(b.sum()-b)/7
            stats.append(dict(**group,**expected,pooled=np.average(a,weights=denominators[:,j]),
                   drop_min=reduced.min(),drop_max=reduced.max(),drop_bank_min=left.min(),drop_bank_max=left.max()))
            for category,names,evals,omit in (("product",P,a,reduced),("bank",range(8),b,left)):
                for name,e,u in zip(names,evals,omit,strict=True):
                    items.append(dict(**group,axis=category,target=name,observed=e,rest=u))
            for arm,prob,mean,effect in zip(SHORT,weights.mean((0,1)),y.mean((0,1)),(weights*y).mean((0,1)),strict=True):
                chosen.append(dict(**group,arm=arm,freq=prob,mean=mean,selected=effect,uncoupled=prob*mean))
            if (k,l) in ((1,1),(5,1),(5,7)):
                for axis,axis_name,remaining in ((0,"product","bank"),(1,"bank","product")):
                    px=permutation(weights.swapaxes(0,axis),y.swapaxes(0,axis))
                    assert abs(px[0]-expected["actual"])<1.e-9
                    assert abs(px.mean()-expected["mix"]-expected[remaining])<1.e-9
                    nulls.append(dict(**group,axis=axis_name,n=len(px),orig=px[0],mean=px.mean(),
                         lo=np.quantile(px,.025),hi=np.quantile(px,.975),smaller=(px<px[0]-EPS).sum(),
                         tie=(abs(px-px[0])<=EPS).sum()))
    table("covariance.csv",stats)
    table("identity.csv",items)
    table("coupling.csv",chosen)
    table("reorder.csv",nulls)
    save("summary.json",dict(inputs=parents(),rows=len(stats),checks="original rank metrics and alignment; no inferential permutation test"))


if __name__=="__main__":
    main()
