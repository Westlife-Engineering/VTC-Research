"""Additional quality comparisons with all eight conditional D readouts. No timing inference."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from additional import resample
from redistribution.catalog import METHODS as PRIOR
from signalops import statistics as st
from signalops.provenance import ARMS,checked,read,sha
from .catalog import NORMAL

CANDIDATES = ('K16NearScale','K16Bis')
CONDITIONAL = tuple(k for k,v in PRIOR.items() if v['k']==16 and k not in NORMAL)
assert len(CONDITIONAL)==8 and all(x.startswith('K16x') for x in CONDITIONAL)
METRICS = dict(coverage='tiny',miss='tiny',gated_coverage='tiny',gated_actual='all',false_open='normal')
EPS = st.EPSILON


def source(stage,roster,methods):
    folder = stage/'scored'
    rec = read(folder/'score.json')
    assert rec['quality']==sha(stage/'quality-accepted.json')
    assert roster.equals(st.load_roster(checked(folder/'roster.csv',rec['files']['roster.csv'])))
    frame = pd.read_pickle(checked(folder/'images.pkl',rec['files']['images.pkl']))
    frame = frame.loc[frame.area.eq(10)&frame.hot.eq(1)&frame.method.isin(methods)].copy()
    assert len(frame)==len(methods)*4*926 and frame.ref.eq('K16').all()
    frame['opened'] = frame.opened.astype(float)
    frame['gated_coverage'] = frame.coverage*frame.opened
    frame['gated_actual'] = frame.actual*frame.opened
    frame['false_open'] = frame.opened
    panels = {}
    for (a,m),p in frame.groupby(['arm','method']):
        x = p.set_index('uid',verify_integrity=True).sort_index()
        assert x.index.equals(roster.index) and x.kind.equals(roster.kind) and x.group.equals(roster.group)
        panels[a,m] = x
    assert set(panels)==set(itertools.product(ARMS,methods))
    return panels


def paired(roster,x,y,mask):
    res,sens = st.paired_metric(roster,x,y,mask)
    assert res['bootstrap_valid']==2000
    grouped = (x-y).where(mask).groupby([roster[k] for k in ('db','category','group')]).mean()
    by_class = grouped.groupby(level=[0,1]).mean()
    db = by_class.groupby(level=0).mean()
    without = by_class.drop('vial',level=1).groupby(level=0).mean().mean()
    assert len(by_class)==7 and abs(db.mean()-res['delta'])<EPS
    if mask.equals(roster.kind.eq('tiny')):
        assert len(sens)==1 and sens[0]['category']=='vial'
        assert abs(sens[0]['without_class_delta']-without)<EPS
    return dict(**res,a2=db.a2,real=db.real,without_vial=without)


def compare(stage,old,roster,out):
    prior = source(old,roster,(*CONDITIONAL,*NORMAL))
    current = source(stage,roster,(*CANDIDATES,*NORMAL))
    tests = {k:resample.design(roster,k) for k in ('tiny','normal','all')}
    records,errors = [],[]
    for a in ARMS:
        for name in NORMAL:
            fields = [*METRICS,'x1','x2','y1','y2','side','opened']
            pd.testing.assert_frame_equal(prior[a,name][fields],current[a,name][fields],check_exact=True)
        groups = {**{k:current[a,k] for k in CANDIDATES},**{k:prior[a,k] for k in CONDITIONAL}}
        for metric,scope in METRICS.items():
            plan = tests[scope]
            block = [dict(arm=a,method=m,control=c,metric=metric,
                          **paired(roster,groups[m][metric],groups[c][metric],plan[0]))
                     for m,c in itertools.product(CANDIDATES,CONDITIONAL)]
            panel = pd.concat([df[[metric]].assign(method=k) for k,df in groups.items()]).reset_index()
            errors.append(resample.compare(panel,roster,pd.DataFrame(block),plan))
            records.extend(block)
    assert len(records)==64*len(METRICS)
    frame = pd.DataFrame(records)
    frame.to_csv(out/'prior_paired.csv',index=False)
    panel = frame.set_index(['arm','method','control','metric'],verify_integrity=True)
    full = panel.xs('coverage',level='metric').copy()
    for name in METRICS:
        if name!='coverage':
            full[name] = panel.xs(name,level='metric').delta
    full['fixed_support'] = (full.ci_low.gt(0)&full.status.eq('eligible')&full.change_groups.ge(5)&
        full.a2.gt(EPS)&full.real.gt(EPS)&full.without_vial.gt(EPS)&full.miss.le(EPS))
    full['gated_support'] = (full.fixed_support&full.gated_coverage.gt(EPS)&
        full.gated_actual.le(EPS)&full.false_open.le(.02+EPS))
    assert len(full)==64 and np.isfinite(full.delta).all() and max(errors)<3e-12
    full.reset_index().to_csv(out/'prior_comparisons.csv',index=False)
    return dict(methods=list(CANDIDATES),controls=list(CONDITIONAL),pairs=len(full),rows=len(frame),
                max_error=max(errors),score=sha(old/'scored/score.json'),repeated_panels=4*len(NORMAL))
