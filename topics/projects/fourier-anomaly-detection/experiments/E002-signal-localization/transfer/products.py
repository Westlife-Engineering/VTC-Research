"""Descriptive sensitivity to empirical product composition, not a second gate."""
from __future__ import annotations

import numpy as np

PAIRS=[('Q11','Q01'),('Q11','Q19'),('Harmonic','Q19'),('Harmonic','Q06'),
       ('Harmonic','HarmonicShift'),('Harmonic','HarmonicWeight')]
SLICES={'A-real':('A',['real']),'B-real':('B',['real']),'C-real':('C',['real']),
        'BC-real':('BC',['real']),'ABC-real':('ABC',['real']),
        'C-visa':('C',['visa']),'C-ad':('C',['ad']),'C-ksdd2':('C',['ksdd2']),
        'C-main':('C',['real','visa'])}
METRICS=['coverage','miss','top01']


def panel(classes):
    import pandas as pd
    base=classes.loc[classes.arm.eq('M') & classes.tiny_groups.gt(0)]
    rows=[]
    for name,(folds,dbs) in SLICES.items():
        data=base.loc[base.fold.isin(list(folds))&base.db.isin(dbs)]
        assert data.groupby(['db','category']).fold.nunique().eq(1).all()
        cols=[(k,a,b) for k in METRICS for a,b in PAIRS]
        rng=np.random.default_rng(42)
        means=[]
        medians=[]
        values=[]
        draws=[]
        support=[]
        for db in dbs:
            table=data.loc[data.db==db].pivot(index='category',columns='method',values=METRICS).sort_index()
            delta=np.column_stack([(table[k,a]-table[k,b]).to_numpy() for k,a,b in cols])
            n=len(table)
            assert n and np.isfinite(delta).all()
            support.append(n)
            values.append(delta)
            means.append(delta.mean(axis=0))
            medians.append(np.median(delta,axis=0))
            index=rng.integers(n,size=(2000,n))
            draws.append(delta[index].mean(axis=1))
        pooled=np.vstack(values)
        point=np.mean(means,axis=0)
        center=np.mean(medians,axis=0)
        low,high=np.quantile(np.mean(draws,axis=0),[.025,.975],axis=0)
        eligible=min(support)>=2
        for j,(key,a,b) in enumerate(cols):
            x=pooled[:,j]
            up,down=int((x>1e-12).sum()),int((x< -1e-12).sum())
            rows.append(dict(sample=name,arm='M',metric=key,method=a,control=b,
                classes=len(x),libraries=len(dbs),increased=up,decreased=down,tied=len(x)-up-down,
                delta=point[j],median=center[j],product_low=low[j] if eligible else None,
                product_high=high[j] if eligible else None,draws=2000 if eligible else 0))
    return pd.DataFrame(rows)
