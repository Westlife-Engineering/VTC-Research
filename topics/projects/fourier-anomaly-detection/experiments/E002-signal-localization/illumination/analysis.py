"""Subject-wise lighting pairs, followed by scene and class means. No new thresholds."""
from __future__ import annotations

import numpy as np
import pandas as pd

from redistribution.recheck import RESULTS,close,keyed,rows
from signalops import statistics as st
from signalops.provenance import ARMS,checked,read,sha
from .pairs import describe
from .run import COUNTS,INPUTS,LEVELS,METHODS,NAMES,STD

ID = ['arm','method']
PANEL = [*ID,'category']
SUBJECT = ['category','group','stratum']
METRICS = ('normal_open','tiny_open','coverage','miss','gated','expected','gated_expected')
PRODUCTS = ['gate','position','gate_expected','position_expected']
EPS = st.EPSILON


def lights(data):
    records = []
    for (a,m,c),group in data.groupby(PANEL,sort=True):
        conditions = {name:panel.set_index('group',verify_integrity=True) for name,panel in group.groupby('light')}
        assert set(conditions)==set(LEVELS[:COUNTS[c][-1]])
        for light in LEVELS[1:COUNTS[c][-1]]:
            r = describe(conditions[STD],conditions[light])
            assert (r['normal_n'],r['tiny_n'])==COUNTS[c][1:3]
            records.append(dict(arm=a,method=m,category=c,light=light,**r))
    return pd.DataFrame(records)


def originals(table):
    old,macro = {},{}
    for name,methods in METHODS.items():
        for f,label in [('light',old),('class_metrics',macro)]:
            public = [q for q in rows(RESULTS/name/('tables/'+f+'.csv.gz'))
                      if q['method'] in methods and q['category'] in COUNTS
                      and float(q.get('area',10))==10 and float(q.get('hot',1))==1]
            label.update(keyed(public,PANEL+(['light'] if f=='light' else [])))
    assert len(old)==1000 and len(macro)==160
    for r in table.to_dict('records'):
        for light,tag in [(STD,'base'),(r['light'],'other')]:
            prior = old[r['arm'],r['method'],r['category'],light]
            for kind in ('normal','tiny'):
                assert int(prior[kind+'_images'])==r[kind+'_n']
            for field,name in [('normal_open','false_open'),('coverage','tiny_coverage'),('miss','tiny_miss')]:
                close(prior[name],r[field+'_'+tag])
    return macro


def aggregates(table):
    frame = table.copy()
    for key in (*METRICS,'auc'):
        frame[key+'_delta'] = frame[key+'_other']-frame[key+'_base']
    fields = [key+'_'+label for key in (*METRICS,'auc') for label in ('base','other','delta')]+PRODUCTS
    cls = frame.groupby(PANEL)[fields].mean()
    main = cls.groupby(level=ID).mean()
    return cls,main


def check_all_lights(cls,old):
    src = keyed(rows(RESULTS/'ties/tables/classes.csv.gz'),PANEL)
    for k,r in cls.iterrows():
        count = COUNTS[k[-1]][-1]
        for field,name in [('normal_open','false_open'),('tiny_open','tiny_open'),('coverage','coverage'),
                           ('miss','miss'),('gated','gated_coverage'),('expected','expected'),
                           ('gated_expected','gated_expected')]:
            prior = src[k] if 'expected' in field else old[k]
            close((r[field+'_base']+(count-1)*r[field+'_other'])/count,prior[name])


def paired(values):
    """One net difference for each scene, not one independent observation per light."""
    rng = np.random.default_rng(st.BOOTSTRAP_SEED)
    independent = np.random.default_rng(st.BOOTSTRAP_SEED)
    draws,n,check,changed = [],0,[],0
    for _,block in values.sort_index().groupby(level='category'):
        panel = block.rename('delta').reset_index()
        assert panel.stratum.nunique()==1 and panel.group.is_unique
        x = panel.delta.to_numpy()
        assert np.isfinite(x).all()
        draws.append(st.bootstrap_class(panel,rng))
        k = len(x)
        idx = independent.choice(k,size=(st.BOOTSTRAP_DRAWS,k),replace=True)
        bins = np.bincount((idx+np.arange(len(idx))[:,None]*k).ravel(),minlength=len(idx)*k)
        check.append((bins.reshape(-1,k)@x)/k)
        changed += int((np.abs(x)>EPS).sum())
        n += k
    assert len(draws)==4
    result = np.mean(draws,axis=0)
    diff = float(np.max(np.abs(result-np.mean(check,axis=0))))
    assert diff<3.e-12 and np.isfinite(result).all() and len(result)==2000
    lo,hi = np.quantile(result,[.025,.975])
    state = 'eligible' if changed>=5 else 'too-few-change-groups'
    if state=='eligible' and hi-lo<=EPS:
        state = 'degenerate-bootstrap'
    if state!='eligible':
        lo=hi=np.nan
    return dict(groups=n,change_groups=changed,ci_low=lo,ci_high=hi,status=state,
                bootstrap_valid=len(result),bootstrap_error=diff)


def support(data,cls,main):
    d = data.copy()
    for kind in ('tiny','normal'):
        d[kind+'_open'] = d.opened.where(d.kind.eq(kind))
    d['gated'] = d.opened*d.coverage
    d['gated_expected'] = d.opened*d.expected
    key = ID+SUBJECT
    first = d[d.light.eq(STD)].set_index(key,verify_integrity=True)[list(METRICS)].sort_index()
    others = d[d.light.ne(STD)].groupby(key)[list(METRICS)].mean()
    assert first.index.equals(others.index) and first.isna().equals(others.isna())
    records = []
    for (a,m),values in (others-first).groupby(level=ID):
        for metric in METRICS:
            series = values[metric].droplevel(ID).dropna()
            info = paired(series)
            assert info['groups']==(27 if metric=='normal_open' else 35)
            v = series.groupby(level='category').mean()
            delta = main.at[(a,m),metric+'_delta']
            close(delta,v.mean())
            np.testing.assert_allclose(v.to_numpy(),cls.loc[(a,m),metric+'_delta'].reindex(v.index).to_numpy(),
                                       atol=1.e-12,rtol=0)
            records.append(dict(arm=a,method=m,metric=metric,delta=delta,
                without_fabric=v.drop('fabric').mean(),without_vial=v.drop('vial').mean(),
                classes_up=(v>EPS).sum(),classes_down=(v<-EPS).sum(),classes_same=(v.abs()<=EPS).sum(),**info))
    return pd.DataFrame(records)


def summarize(folder,out):
    rec = read(folder/'receipt.json')
    data = pd.read_pickle(checked(folder/'images.pkl',rec['files']['images.pkl']))
    assert set(data.method)==set(NAMES) and set(data.arm)==set(ARMS) and len(data)==40*378
    frame = lights(data)
    macro = originals(frame)
    cls,main = aggregates(frame)
    check_all_lights(cls,macro)
    audit = support(data,cls,main)
    payload = dict(contrasts=frame,classes=cls.reset_index(),main=main.reset_index(),decision=audit)
    counts = {k:len(v) for k,v in payload.items()}
    assert counts==dict(contrasts=840,classes=160,main=40,decision=280)
    for name,block in payload.items():
        block.to_csv(out/(name+'.csv'),index=False)
    return dict(files={p.name:sha(p) for p in out.glob('*.csv')},score=sha(folder/'receipt.json'),
                inputs=INPUTS,rows=counts,draws=2000,bootstrap_error=float(audit.bootstrap_error.max()),
                eligible=int(audit.status.eq('eligible').sum()))
