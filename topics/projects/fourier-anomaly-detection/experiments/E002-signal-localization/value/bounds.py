"""Descriptive headroom within a specified family of already scored A0 responses."""
from __future__ import annotations

import numpy as np
import pandas as pd
from .development import CORE, PAIRS


def as_matrix(regs,name):
    r=regs[name].unstack('method')
    assert not r.isna().any().any()
    return r


def image_mean(x):
    return x.groupby(level='uid').mean()


def macro(x,cat):
    means=image_mean(x)
    return means.groupby(cat.reindex(means.index)).mean().mean()


def budgets(hit,no_contact,cat,names):
    """All hits are single-method half-component hits. Do not combine pixels."""
    cols=list(names)
    h=hit[cols]
    a=image_mean(h)
    per=a.groupby(cat).mean()
    assert len(per) and (cat.loc[a.index].notna()).all()
    miss=no_contact[cols].groupby(level='uid').min().astype(bool)
    union=h.any(axis=1)
    r=dict(pool='+'.join(cols) if len(cols)<=5 else 'all16',method_count=len(cols),
           products=len(per),images=len(a),regions=len(h),fixed=per.mean().max(),
           by_product=per.max(axis=1).mean(),by_image=a.max(axis=1).groupby(cat).mean().mean(),
           union=macro(union,cat),all_uncovered=int((~union).sum()),all_hit=int(h.all(axis=1).sum()),
           all_zero_contact=int(no_contact[cols].all(axis=1).sum()),
           no_image_hit=int(a.max(axis=1).eq(0).sum()),every_method_missed=int(miss.all(axis=1).sum()),
           no_hit_fraction=a.max(axis=1).eq(0).groupby(cat).mean().mean(),
           missed_fraction=miss.all(axis=1).groupby(cat).mean().mean())
    for x,y in zip(('fixed','by_product','by_image'),('by_product','by_image','union')):
        assert r[x]<=r[y]+1e-12
    assert r['all_zero_contact']<=r['all_uncovered'] and r['every_method_missed']<=r['no_image_hit']
    return r


def by_method(hit,miss,high,cat,names):
    pool=list(names)
    rows=[]
    all_covered=hit[pool].sum(axis=1)
    all_high=high[pool].sum(axis=1)
    for m in names:
        half=hit[m].astype(bool)
        good=high[m].astype(bool)
        untouched=miss[m].astype(bool)
        exclusive=half & (all_covered==1)
        potential=good & ~half
        rows.append(dict(pool='core' if len(names)==len(CORE) else 'all16',method=m,
             regions=len(half),covered=int(half.sum()),untouched=int(untouched.sum()),
             coverage=macro(half,cat),miss=untouched.groupby(level='uid').min().groupby(cat).mean().mean(),
             unique=int(exclusive.sum()),unique_macro=macro(exclusive,cat),
             unique_products=cat.loc[exclusive[exclusive].index.get_level_values('uid')].nunique(),
             high=int(good.sum()),high_covered=int((good&half).sum()),high_untouched=int((good&untouched).sum()),
             high_without_half=int(potential.sum()),high_without_half_macro=macro(potential,cat),
             high_repaired=macro(good|half,cat),exclusive_high=int((good&(all_high==1)).sum()),
             hit_despite_low=int((half&~good).sum()),
             recoverable_elsewhere=int((potential & (all_covered>0)).sum())))
    return rows


def paired(hit,cat):
    rows=[]
    for a,b in PAIRS:
        d=hit[a].astype(int)-hit[b].astype(int)
        x=image_mean(d)
        classes=x.groupby(cat).mean()
        pos=(x>0)
        neg=(x<0)
        rows.append(dict(method=a,control=b,regions=len(d),images=len(x),classes=len(classes),
                    left=int((d>0).sum()),right=int((d<0).sum()),both=int((hit[a]&hit[b]).sum()),
                    neither=int((~hit[a]&~hit[b]).sum()),left_macro=macro(d>0,cat),right_macro=macro(d<0,cat),
                    gained=int(pos.sum()),lost=int(neg.sum()),tied=int((x==0).sum()),
                    positive=int((classes>1e-12).sum()),negative=int((classes< -1e-12).sum()),
                    tied_products=int((classes.abs()<=1e-12).sum()),delta=classes.mean(),
                    image_left_only=x.clip(lower=0).groupby(cat).mean().mean(),
                    image_right_only=(-x).clip(lower=0).groupby(cat).mean().mean()))
    return rows


def profile(regs,labels,hit,miss,high):
    """Use split metadata only after each prediction has been sealed."""
    geo=regs.xs(CORE[0],level='method').reindex(hit.index)[['shape','edge','pixels']].copy()
    geo['multiple']=geo.groupby(level='uid').pixels.transform('size')>1
    geo=geo.join(labels[['category','very_small','high_texture','pixels']].rename(columns={'pixels':'total'}),
                 on='uid',validate='many_to_one')
    assert (geo.groupby(level='uid').pixels.transform('sum')==geo.total).all()
    names=list(CORE)
    h,z,e=hit[names],miss[names],high[names]
    frame=pd.DataFrame(dict(shared_gap=~h.any(axis=1),no_contact=z.all(axis=1),
                            low_for_all=~e.any(axis=1),strong_but_uncovered=e.any(axis=1)&~h.any(axis=1),
                            exactly_one=h.sum(axis=1)==1,all_hit=h.all(axis=1)),index=h.index)
    for m in CORE:
        frame[m]=h[m]
        frame[m+'_only']=h[m]&frame.exactly_one
        frame[m+'_no_contact']=z[m]
    rows=[]
    for axis in ['all','category','shape','edge','multiple','very_small','high_texture']:
        for level,g in ([('all',geo)] if axis=='all' else geo.groupby(axis)):
            sub=frame.loc[g.index]
            table=image_mean(sub).groupby(labels.category).mean()
            rates=table.mean().to_dict()
            assert abs(rates['shared_gap']+macro(h.loc[g.index].any(axis=1),labels.category)-1)<1e-12
            rows.append(dict(attribute=axis,level=str(level),products=len(table),regions=len(g),
                             images=g.index.get_level_values('uid').nunique(),
                             raw_gap=int(sub.shared_gap.sum()),raw_no_contact=int(sub.no_contact.sum()),
                             raw_low=int(sub.low_for_all.sum()),raw_strong_gap=int(sub.strong_but_uncovered.sum()),
                             **rates))
    return rows


def build(labels,image,regs):
    hit=as_matrix(regs,'covered').astype(bool)
    no_contact=as_matrix(regs,'miss').astype(bool)
    high=as_matrix(regs,'top01').ge(.5)
    assert not (hit&no_contact).any().any()
    cat=labels.category
    assert len(hit.columns)==16
    for frame,k in [(image_mean(hit),'coverage'),(no_contact.groupby(level='uid').min(),'miss')]:
        x=image[k].unstack('method')
        assert set(frame.index)==set(labels.index[labels.tiny])
        assert np.allclose(x.loc[frame.index,frame.columns],frame.values,rtol=0,atol=1e-14)
    all_names=tuple(sorted(hit.columns))
    return dict(headroom=[budgets(hit,no_contact,cat,s) for s in (*PAIRS,CORE,all_names)],
                exclusive=[r for s in (CORE,all_names) for r in by_method(hit,no_contact,high,cat,s)],
                alternatives=paired(hit,cat),structure=profile(regs,labels,hit,no_contact,high))
