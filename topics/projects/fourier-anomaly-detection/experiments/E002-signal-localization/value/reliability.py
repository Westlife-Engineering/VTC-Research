"""Within-product rank diagnostics. No sign selection, thresholds, fitted routes or new predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from .development import CORE, PAIRS, RGB, PRE, POST


def ordinal(values,sign):
    x=np.asarray(values,dtype=float)
    p=np.asarray(sign)
    if x.ndim!=1 or x.shape!=p.shape or not np.isfinite(x).all() or not np.isfinite(p).all():
        raise ValueError('invalid observations')
    left=x[p>0]
    right=x[p<0]
    if not len(left) or not len(right):
        return None
    better=np.greater.outer(left,right)
    equal=np.equal.outer(left,right)
    return float((better.sum()+.5*equal.sum())/better.size)


def summary(values):
    x=np.asarray(values,dtype=float)
    assert np.isfinite(x).all()
    loo=(x.sum()-x)/(len(x)-1) if len(x)>1 else []
    return dict(products=len(x),above=int((x>.5+1e-12).sum()),below=int((x<.5-1e-12).sum()),
                equal=int((np.abs(x-.5)<=1e-12).sum()),average=np.mean(x) if len(x) else None,
                median=np.median(x) if len(x) else None,omit_low=np.min(loo) if len(loo) else None,
                omit_high=np.max(loo) if len(loo) else None)


def spearman(x,y):
    a,b=np.asarray(pd.Series(x).rank()),np.asarray(pd.Series(y).rank())
    assert len(a)==len(b) and np.isfinite(a).all() and np.isfinite(b).all()
    a,b=a-a.mean(),b-b.mean()
    denom=np.linalg.norm(a)*np.linalg.norm(b)
    return float((a@b)/denom) if denom else None


def product_trend(x,y):
    assert x.index.equals(y.index) and x.index.is_unique
    partial=[spearman(x.drop(i),y.drop(i)) for i in x.index]
    valid=[r for r in partial if r is not None]
    return dict(products=len(x),rho=spearman(x,y),omissions=len(valid),
                omit_low=min(valid,default=None),omit_high=max(valid,default=None))


def outcomes(labels,image):
    rows=image[['coverage','miss']].unstack('method')
    idx=labels.index[labels.tiny]
    half=rows['coverage'].loc[idx,list(CORE)]
    miss=rows['miss'].loc[idx,list(CORE)]
    assert not half.isna().any().any() and not miss.isna().any().any()
    assert labels.group.is_unique
    for name in CORE:
        yield 'any_half',name,'',2*half[name].gt(0).astype(int)-1
        yield 'any_contact',name,'',1-2*miss[name]
    for left,right in PAIRS:
        yield 'relative',left,right,half[left]-half[right]


def build(labels,image,query,signal,cal):
    idx=labels.index[labels.tiny]
    assert idx.equals(query.index[query.index.isin(idx)])
    cat=labels.loc[idx,'category']
    means=image.coverage.unstack('method').loc[idx,list(CORE)].groupby(cat).mean().reindex(cal.index)
    assert len(means)==len(cal) and not means.isna().any().any()
    byproduct,cues,trend=[],[],[]
    for target,a,b,y in outcomes(labels,image):
        assert idx.equals(y.index)
        z=signal.xs(a,level='method').loc[idx]
        if b:
            z=z-signal.xs(b,level='method').loc[idx]
        x=query.loc[idx,list(PRE)].join(z[list(POST)],validate='one_to_one')
        assert y.index.equals(x.index)
        title=dict(target=target,method=a,control=b)
        sub=[]
        for c,grp in x.groupby(cat):
            diff=y.loc[grp.index]
            item=dict(**title,category=c,images=len(grp),left=int((diff>0).sum()),
                      right=int((diff<0).sum()),tied=int((diff==0).sum()),
                      **{k:ordinal(grp[k],diff) for k in x.columns})
            sub.append(item)
        byproduct.extend(sub)
        for minimum in (1,3):
            use=[d for d in sub if min(d['left'],d['right'])>=minimum]
            for k in x.columns:
                support='native' if k=='texture' else 'M_RGB' if k in RGB else (
                         'five_maps' if k=='agreement' else 'two_maps' if b else 'one_map')
                cues.append(dict(**title,cue=k,requires=support,calibration_normals=32 if k=='cal_rank' else 0,
                                 min_each=minimum,
                                 left=sum(d['left'] for d in use),right=sum(d['right'] for d in use),
                                 tied=sum(d['tied'] for d in use),**summary([d[k] for d in use])))
        if target=='any_contact':
            continue
        answer=means[a]-means[b] if b else means[a]
        for k in RGB:
            trend.append(dict(method=a,control=b,cue=k,calibration_normals=32,**product_trend(cal[k],answer)))
    profiles=[]
    for c,r in cal.iterrows():
        f=labels[labels.category==c]
        profiles.append(dict(category=c,normal_calibration=32,tiny_groups=int(f.tiny.sum()),
                         **r.to_dict(),**means.loc[c].to_dict()))
    return dict(concordance=cues,concordance_class=byproduct,calibration_products=profiles,
                calibration_trends=trend)
