"""Marginalize router draws in both splits. Count strict threshold crossings per product."""
from collections import defaultdict
import numpy as np

from common6 import ALL, require
from mechanism6 import fraction_tables, order_tables
import equal_replay as p
from expectation import weighted_auc
from equal_support.quantile import above, cutoff_cdf

PANELS=tuple(p.POS[g,s,d,p.SEEDS[0]] for g,s in p.GRID for d in p.SIDE)
L=len(PANELS)
METRICS=('micro_tp','fp','tp','auroc')


def outcomes(y,cal,test,pc,pt):
    curve=cutoff_cdf(cal,pc)
    prob=above(test,pt,curve)
    require(np.min(prob)>=0 and np.max(prob)<=1.+1.e-10,'alarms')
    rates=weighted_auc(y>0,test,pt)
    effect=rates.reshape(4,7,2,2)
    delta=effect[:,:,:,0]-effect[:,:,:,1]
    require(np.max(abs(delta-delta[:,[-1]]*np.asarray(p.DOSES)[None,:,None]))<1.e-9,
            'inconsistent symmetric response')
    counts=np.column_stack([prob[y==1].sum(0),prob[y==0].sum(0),prob[y>0].sum(0),rates])
    ctrl=counts.reshape(4,7,4,4)[:,0]
    require(np.max(abs(ctrl-ctrl[:1,:1]))<1.e-9,'different zero-dose controls')
    values,cdf=curve
    mean=values[0]+np.sum(np.diff(values)[:,None]*(1.-cdf[:-1]),axis=0)
    return counts,mean,len(values)


def lookup(a):
    info=p.DESIGN[a]
    return {k:info[k] for k in ('arm','group','dose','direction')}


def level(probs,risk):
    return p.expand(probs,risk>=2.).reshape(len(risk),L,len(p.COLS))


def labels(q):
    return np.array([0 if not t['gold'] else 1 if t.get('micro') else 2 for t in q])


def variants(x,idx,mu):
    a=x[np.ix_(idx,p.COLS)]
    drift=mu[p.KEEP]-mu[p.ANCHOR]
    return dict(actual=a,removed=a-drift,only=x[idx,p.HOST[p.ANCHOR]][:,None]+drift)


def stratified(ds,q,x,meta):
    cq,cx,cal=p.data('cal',ds,p.check())
    for unit in ('sha256','group_id'):
        require(not {r[unit] for r in q}&{r[unit] for r in cq},'calibration/test overlap')
    cats=sorted({r['category'] for r in q})
    y=labels(q)
    product=[]
    sums=defaultdict(list)
    for cat in cats:
        ci=np.flatnonzero([r['category']==cat for r in cq])
        ti=np.flatnonzero([r['category']==cat for r in q])
        require(len(ci)>0 and not labels([cq[i] for i in ci]).any(),'calibration')
        pc=level(cal['probability'][ci],cal['risk'][ci])
        pt=level(meta['probability'][ti],meta['risk'][ti])
        mu=p.normal_response(ds,cat).mean(0)
        cs=variants(cx,ci,mu)
        for name,data in variants(x,ti,mu).items():
            values,mean,width=outcomes(y[ti],cs[name],data,pc,pt)
            sums[name].append(values)
            for j,a in enumerate(PANELS):
                product.append(dict(dataset=ds,category=cat,kind=name,**lookup(a),cal=len(ci),
                    normal=int((y[ti]==0).sum()),positive=int((y[ti]>0).sum()),micro=int((y[ti]==1).sum()),
                    threshold_support_grid=width,expected_cut=mean[j],
                    **dict(zip(METRICS,values[j],strict=True))))
    averaged=[]
    for name,items in sums.items():
        values=np.sum(items,axis=0)
        values[:,-1]/=len(cats)
        for j,a in enumerate(PANELS):
            averaged.append(dict(dataset=ds,kind=name,**lookup(a),
                                 **dict(zip(METRICS,values[j],strict=True))))
    require(len(averaged)==3*L and len(product)==len(cats)*3*L,'exact expectation coverage')
    return averaged,product


def geometry(ds,q,x,meta):
    order=p.open_column(ds,'test','order')[:,p.ORD].astype(np.int64)
    n=len(q)
    y=labels(q)
    micro=y==1
    cost=meta['cost']
    utility=meta['utility']
    prob=level(meta['probability'],meta['risk'])
    loc=np.full(len(ALL),-1)
    loc[p.COLS]=np.arange(len(p.COLS))
    index=loc[meta['choices'][:,1:]]
    require((index>=0).all() and np.array_equal(x[:,len(ALL)+1:len(ALL)+len(p.PATHS)],
           np.take_along_axis(x,meta['choices'][:,1:],axis=1)),'bad readout')
    expected=[]
    area=np.zeros_like(cost)
    hit=np.zeros_like(cost)
    full=np.zeros_like(cost)
    for i in np.flatnonzero(micro):
        ranks=order_tables(order[i],p.ANCHOR)[0]
        values,partial,entire=fraction_tables(ranks,*q[i]['target'])
        area[i],hit[i],full[i]=(v[p.KEEP,-1] for v in (values,partial,entire))
    summaries={}
    drawn={}
    for field,arr in dict(area=area,full=full,hit=hit,proxy=utility,change=cost*192,same=cost==0).items():
        weighted=np.einsum('iak,ik->ia',prob,arr)
        sample=np.take_along_axis(arr,index,axis=1).reshape(n,L,len(p.SEEDS)).mean(2)
        summaries[field+'_micro']=weighted[micro].mean(0)
        drawn[field+'_micro']=sample[micro].mean(0)
        if field in ('proxy','change','same'):
            summaries[field]=weighted.mean(0)
            drawn[field]=sample.mean(0)
    for j,a in enumerate(PANELS):
        expected.append(dict(dataset=ds,**lookup(a),n=n,micro=int(micro.sum()),
                    **{'expected_'+k:v[j] for k,v in summaries.items()},
                    **{'sampled_'+k:v[j] for k,v in drawn.items()}))
    # U53 and the absolute replacement level match before random sampling.
    for k in ('change','change_micro','proxy','proxy_micro'):
        means=summaries[k].reshape(4,7,4)
        require(abs(means-means[:1]).max()<1.e-9,'unequal support')
        if k.startswith('change'):
            require(abs(means-means.ravel()[0]).max()<1.e-9,'replacement drift')
    return expected


def analytic(ds,q,x,meta):
    expected,products=stratified(ds,q,x,meta)
    rows=geometry(ds,q,x,meta)
    return dict(expectation=expected,by_law=products,geometry=rows)
