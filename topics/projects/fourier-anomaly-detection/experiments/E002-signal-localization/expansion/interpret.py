"""Link paired exploratory endpoints without ranking methods or mixing input scales."""
from __future__ import annotations

import numpy as np
import pandas as pd

from signalops.provenance import ARMS
from signalops.statistics import EPSILON as EPS

PAIR = ['arm','method','control']
ENDPOINTS = ['coverage','miss','first','region_miss','gated_coverage','gated_actual','false_open','tiny_open']


def read_csv(path):
    return pd.read_csv(path,float_precision='round_trip')


def contrasts(folder,required):
    """Combine *all* registered contrasts and decompose by database and leave-one-class-out."""
    paired = read_csv(folder/'paired.csv')
    names = read_csv(folder/'class_metrics.csv')
    tiny = names.loc[names.area.eq(10)&names.hot.eq(1)].copy()
    assert set(tiny.db)=={'a2','real'}
    cls = tiny.set_index(['arm','method','db','category'],verify_integrity=True)
    panel = paired.loc[paired.area.eq(10)].set_index(PAIR+['metric'],verify_integrity=True)
    assert set(panel.index.get_level_values('metric'))==set(ENDPOINTS)
    main = panel.xs('coverage',level='metric').sort_index().copy()
    index = main.index
    p = main[['delta','ci_low','ci_high','candidate_mean','opponent_mean','change_groups','group_increased',
              'group_decreased','group_tied','paired_groups','status','bootstrap_valid']].copy()
    for metric in ENDPOINTS[1:]:
        item = panel.xs(metric,level='metric').loc[index]
        p[metric] = item.delta
        if metric in ('miss','gated_coverage','false_open'):
            p[metric+'_lo'] = item.ci_low
            p[metric+'_hi'] = item.ci_high
    numerics = [*ENDPOINTS]
    by_method = cls[numerics].reset_index()
    joined = index.to_frame(index=False).merge(by_method,on=['arm','method'],validate='many_to_many')
    joined = joined.merge(by_method.rename(columns={'method':'control'}),
                          on=['arm','control','db','category'],suffixes=('_m','_c'),validate='many_to_one')
    assert not joined.duplicated(PAIR+['category']).any() and len(joined)==len(index)*7
    for metric in numerics:
        joined[metric] = joined[metric+'_m']-joined[metric+'_c']
    assert joined[numerics].notna().all().all()
    means = joined.groupby([*PAIR,'db'])[numerics].mean()
    overall = means.groupby(PAIR).mean().loc[index]
    for metric in numerics:
        np.testing.assert_allclose(overall[metric],p['delta' if metric=='coverage' else metric],rtol=0,atol=EPS)
    for db in ('a2','real'):
        cols = means.xs(db,level='db').loc[index]
        p[db] = cols.coverage
        p[db+'_miss'] = cols.miss
        p[db+'_gated'] = cols.gated_coverage
    omit = {}
    for c in sorted(joined.category.unique()):
        omit[c] = joined.loc[joined.category.ne(c)].groupby(PAIR+['db']).coverage.mean().groupby(PAIR).mean()
    leave_one_out = pd.DataFrame(omit).loc[index]
    p['without_vial'] = leave_one_out.vial
    p['worst_omission'] = leave_one_out.min(axis=1)
    p['omitted_at_min'] = leave_one_out.idxmin(axis=1)
    p['better_classes'] = (joined.coverage>EPS).groupby([joined[c] for c in PAIR]).sum().loc[index]
    p['worse_classes'] = (joined.coverage<-EPS).groupby([joined[c] for c in PAIR]).sum().loc[index]
    weak = read_csv(folder/'weak.csv')
    weak = weak.loc[weak.area.eq(10)&weak.category.eq('vial')&weak.metric.eq('coverage')]
    weak = weak.set_index(PAIR,verify_integrity=True).loc[index]
    np.testing.assert_allclose(p.without_vial,weak.without_class_delta,rtol=0,atol=EPS)
    assert weak.paired_groups.eq(1).all()
    p['interval_positive'] = (p.ci_low>0)&p.status.eq('eligible')&(p.change_groups>=5)
    p['both_positive'] = (p.a2>EPS)&(p.real>EPS)
    p['miss_not_higher'] = p.miss<=EPS
    p['fixed_support'] = p.interval_positive&p.both_positive&(p.without_vial>EPS)&p.miss_not_higher
    p['gated_conditions'] = (p.gated_coverage>EPS)&(p.gated_actual<=EPS)&(p.false_open<=.02+EPS)
    p['gated_support'] = p.fixed_support&p.gated_conditions
    focus = {(a,m,c) for a in ARMS for m,controls in required.items() for c in controls}
    assert focus<=set(p.index) and len(focus)==4*sum(map(len,required.values()))
    p['focal'] = p.index.isin(focus)
    p.reset_index().to_csv(folder/'contrasts.csv',index=False)
    if not focus:
        return p,None
    subset = p[p.focal].reset_index()
    summary = subset.groupby(['arm','method']).agg(
        n_controls=('control','size'),coverage=('candidate_mean','first'),least_gain=('delta','min'),
        least_lower=('ci_low','min'),intervals=('ci_low','count'),least_a2=('a2','min'),
        least_real=('real','min'),least_without_vial=('without_vial','min'),
        largest_miss_change=('miss','max'),least_gated_gain=('gated_coverage','min'),
        largest_area_change=('gated_actual','max'),largest_false_change=('false_open','max'),
        positive_intervals=('interval_positive','sum'),positive_both=('both_positive','sum'),
        nonincreasing_miss=('miss_not_higher','sum'),fixed_all=('fixed_support','all'),
        gated_all=('gated_support','all'),min_changed_groups=('change_groups','min'),
        declined_on_omission=('worst_omission',lambda v:int((v<-EPS).sum())))
    # Missing intervals cannot satisfy the all-comparators criterion.
    summary.loc[summary.n_controls.ne(summary.intervals),'least_lower'] = np.nan
    assert len(summary)==4*len(required)
    assert not summary.loc[summary.n_controls.ne(summary.intervals),'fixed_all'].any()
    for (a,m),r in summary.iterrows():
        assert r.n_controls==len(required[m])
        assert abs(p.loc[(a,m),'candidate_mean'].max()-p.loc[(a,m),'candidate_mean'].min())<EPS
    summary.reset_index().to_csv(folder/'focal.csv',index=False)
    return p,summary
