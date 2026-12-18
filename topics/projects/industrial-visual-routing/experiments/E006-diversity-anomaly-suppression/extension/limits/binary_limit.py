"""Retrospective limits when only the two endpoints of a fixed binary gate may vary."""
from dataclasses import dataclass
import numpy as np

from common6 import require
from limit import frontier, best


@dataclass(frozen=True)
class Option:
    false:int
    tiny:int
    positive:int
    left:int
    right:int


def thresholds(cal,gate):
    """kth largest over two sorted lists equals the best minimum over splits of k."""
    n,m=cal.shape
    k=n-(95*n+99)//100+1
    def head(values):
        out=np.full((k+1,m),-np.inf)
        out[0]=np.inf
        end=min(len(values),k)
        if end:
            out[1:end+1]=np.sort(values,axis=0)[-end:][::-1]
        return out
    low,high=head(cal[~gate]),head(cal[gate])
    t=np.full((m,m),-np.inf)
    for j in range(k+1):
        np.maximum(t,np.minimum(low[j,:,None],high[k-j,None,:]),out=t)
    require(np.isfinite(t).all(),'invalid rank')
    return t


def counts(scores,gate,use,cuts):
    """Rows select the low endpoint. Columns select the high endpoint."""
    def larger(x,c):
        if not len(x):
            return np.zeros(c.shape,dtype=np.int64)
        x=np.sort(x.T,axis=1)
        return x.shape[1]-np.stack([np.searchsorted(v,q,side='right') for v,q in zip(x,c,strict=True)])
    return larger(scores[use&~gate],cuts)+larger(scores[use&gate],cuts.T).T


def credits(neg,pos):
    """Twice the number of positive wins with half-credit for ties, each ordered pair."""
    out=np.zeros((neg.shape[1],pos.shape[1]),np.int64)
    if len(neg)*len(pos):
        for i,x in enumerate(np.sort(neg.T,axis=1)):
            y=np.searchsorted(x,pos,'left')+np.searchsorted(x,pos,'right')
            out[i]=y.sum(0)
    return out


def measure(cal,test,cal_high,high,y,micro):
    require(cal.shape[1]==test.shape[1] and len(cal)==len(cal_high)>0 and
            len(test)==len(high)==len(y)==len(micro) and np.all(~micro|y)
            and np.isfinite(cal).all() and np.isfinite(test).all()
            and 0<y.sum()<len(y) and all(v.dtype==bool for v in (cal_high,high,y,micro)),
            'invalid inputs')
    cut=thresholds(cal,cal_high)
    x0,x1=test[~y&~high],test[~y&high]
    z0,z1=test[y&~high],test[y&high]
    total=(np.diag(credits(x0,z0))[:,None]+np.diag(credits(x1,z1))[None,:]
           +credits(x0,z1)+credits(x1,z0).T)
    auc=total/(2*y.sum()*(~y).sum())
    return dict(micro=counts(test,high,micro,cut),tp=counts(test,high,y,cut),
                fp=counts(test,high,~y,cut),auroc=auc)


def options(result,goal):
    m,t,f=[result[k].ravel() for k in ('micro','tp','fp')]
    n=len(result['fp'])
    k,v=(m,t) if goal=='micro' else (t,m)
    index=np.lexsort((-v,-k,f))
    loc=index[np.r_[True,np.diff(f[index])!=0]]
    return [Option(int(f[i]),int(m[i]),int(t[i]),*divmod(int(i),n)) for i in loc]


def maximize(results,cap,goal,personal):
    if personal:
        states=frontier([options(v,goal) for v in results],goal)
        route=best(states,cap)
        if not route:
            return None
        return [(x.left,x.right) for x in route]
    merged={k:sum(v[k] for v in results) for k in results[0]}
    states=frontier([options(merged,goal)],goal)
    route=best(states,cap)
    return None if not route else [(route[0].left,route[0].right)]*len(results)


def report(ds,label,choices,cal,test,cq,tq,cap,condition,cg,tg):
    y=np.array([bool(s['gold']) for s in tq])
    micro=np.array([bool(s.get('micro')) for s in tq])
    cats=np.array([s['category'] for s in tq])
    cc=np.array([s['category'] for s in cq])
    require(set(cc)==set(cats) and not any(s['gold'] for s in cq) and
            not {s['group_id'] for s in tq}&{s['group_id'] for s in cq} and
            len(choices)==test.shape[1],'wrong cohort')
    names=sorted(set(cats))
    scores=[]
    for cat in names:
        i,j=cc==cat,cats==cat
        scores.append(measure(cal[i],test[j],cg[i],tg[j],y[j],micro[j]))
    ranks=np.stack([v['auroc'] for v in scores])
    summary=[]
    detail=[]
    for personal in (False,True):
        if personal:
            use=[np.unravel_index(v.argmax(),v.shape) for v in ranks]
        else:
            v=ranks.mean(0)
            use=[np.unravel_index(v.argmax(),v.shape)]*len(scores)
        for goal in ('auroc','micro','all'):
            route=use if goal=='auroc' else maximize(scores,cap,goal,personal)
            intro=dict(dataset=ds,menu=label,condition=condition,scope='product' if personal else 'dataset',
                       objective=goal)
            result=dict(**intro,size=len(choices),cap=cap if goal!='auroc' else '',
                        possible=int(route is not None),fp='',micro_tp='',tp='',auroc='')
            if route:
                data=[]
                for cat,v,(a,b) in zip(names,scores,route,strict=True):
                    item=dict(**intro,category=cat,low=choices[a],high=choices[b],
                       fp=v['fp'][a,b],micro_tp=v['micro'][a,b],tp=v['tp'][a,b],auroc=v['auroc'][a,b])
                    data.append(item)
                    detail.append(item)
                for k in ('fp','micro_tp','tp','auroc'):
                    result[k]=(np.mean if k=='auroc' else np.sum)([v[k] for v in data])
                require(goal=='auroc' or result['fp']<=cap,'false-positive constraint')
            summary.append(result)
    return summary,detail
