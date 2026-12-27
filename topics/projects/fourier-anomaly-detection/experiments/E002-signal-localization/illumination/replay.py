"""Seal decisions from anonymous scores before attaching the condition labels."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from redistribution.recheck import RESULTS,close,keyed,rows
from redistribution.space import guard
from signalops.provenance import ARMS,ROOT,checked,digest,read,sha
from .run import COUNTS,LEVELS,METHODS,NAMES

KEY = ['arm','method','uid']
POS = ['x1','y1','x2','y2','side']
GATE = ['score','threshold','opened']
SELF = ['coverage','miss']


def decisions(entries,n,m,cut):
    scores = [q['scores'][m] for q in entries[:n]]
    order = (95*(n+1)+99)//100
    assert 19<=n<len(entries) and all(math.isfinite(x) and x>=0 for x in scores)
    assert sorted(scores)[order-1]==cut
    for q in entries[n:]:
        item = q['methods'][m]
        value = item['score']
        assert math.isfinite(value) and value>=0
        xy, = [w[2:7] for w in item['windows'] if w[:2]==[10,10]]
        yield [q['uid'],*xy,value,cut,int(value>cut)]


def blind(parents,out):
    from signalops.pixels import sealed_predictions
    data,seen,order = [],set(),{}
    calls = ncal = 0
    for name,keep in METHODS.items():
        parent = ROOT.parent/parents[name]['run']
        src = parent/'stages'/name
        qa = read(src/'quality-accepted.json')
        assert qa['protocol']==parents[name]['protocol']
        cuts = read(checked(src/'thresholds.json',qa['thresholds']))
        jobs = read(checked(src/'quality-plan.json',qa['plan']))
        info = keyed(rows(RESULTS/name/'tables/thresholds.csv.gz'),('category','arm','method'))
        for job in jobs:
            c,a = job['cat'],job['arm']
            active = [m for m in job['methods'] if m in keep]
            if c not in COUNTS or not active:
                continue
            guard()
            folder = parent/'tasks'/job['task']
            proof = read(checked(folder/'accepted.json',qa['tasks'][job['task']]))
            path = folder/proof['attempt']
            assert read(path/'done.json')==proof and job['kind']=='quality'
            for file in ('seal.json','request.json'):
                checked(path/file,proof['files'][file])
            req,entries = sealed_predictions(path)
            assert job['task']==digest(['quality',req]) and req['protocol']==qa['protocol']
            assert a==req['arm'] and req['methods']==job['methods'] and job['op']==req['op']
            n,normal,tiny,other,lights = COUNTS[c]
            assert len(req['support'])==n and len(req['queries'])==(normal+tiny+other)*lights
            ids = [r['uid'] for r in entries]
            assert order.setdefault(c,ids)==ids and len(set(ids))==len(ids)
            for m in active:
                k = c,a,m
                assert k not in seen
                seen.add(k)
                meta = info[k]
                cut = cuts[c][a][m]
                assert int(meta['n'])==n and int(meta['order'])==(95*(n+1)+99)//100
                assert digest(ids[:n])==meta['uid_list'] and digest(req['reference'])==meta['refs']
                close(meta['threshold'],cut)
                data.extend([a,m,*row] for row in decisions(entries,n,m,cut))
                ncal += n
            calls += 1
    assert seen=={(c,a,m) for c in COUNTS for a in ARMS for m in NAMES}
    assert len(set(sum(order.values(),[])))==138+542
    frame = pd.DataFrame(data,columns=KEY+POS+GATE)
    assert len(frame)==542*40 and ncal==138*40 and not frame.duplicated(KEY).any()
    frame.to_pickle(out/'decisions.pkl')
    return dict(files={'decisions.pkl':sha(out/'decisions.pkl')},cells=len(seen),packets=calls,
                images=len(frame),calibrated=ncal)


def roster_check(roster):
    df = roster[roster.db.eq('a2')]
    assert len(roster)==926 and len(df)==542 and df.group.nunique()==87
    assert not df.duplicated(['group','light']).any()
    assert df.kind.equals(df.stratum)
    assert df.groupby('group')[['category','kind']].nunique().eq(1).all().all()
    for c,(_,n,t,o,l) in COUNTS.items():
        subset = df[df.category.eq(c)]
        assert set(subset.light)==set(LEVELS[:l]) and subset.groupby('group').size().eq(l).all()
        for k,count in zip(('normal','tiny','other'),(n,t,o),strict=True):
            assert (subset.kind==k).sum()==l*count
    assert df.kind.value_counts().to_dict()==dict(tiny=211,normal=167,other=164)
    return df


def confirm_regions(detail,images):
    assert not detail.duplicated(KEY+['component']).any()
    assert (detail.draws==1).all() and (detail.pixels>0).all()
    assert (detail.covered>=0).all() and (detail.covered<=detail.pixels).all()
    assert np.array_equal(detail.covered,detail.covered.astype('int64'))
    observed = 2*detail.covered>=detail.pixels
    assert np.array_equal(observed,detail.ge50)
    result = detail.assign(found=observed).groupby(KEY).agg(
        detected=('found','mean'),total=('covered','sum'),n=('component','size'),pixels=('pixels','sum'))
    anomalous = images[images.kind.ne('normal')].set_index(KEY,verify_integrity=True)
    assert len(result)==len(anomalous)
    result = result.loc[anomalous.index]
    assert np.array_equal(result.n,anomalous.regions) and np.array_equal(result.pixels,anomalous.pixels)
    assert np.array_equal(result.total.eq(0),anomalous.miss)
    np.testing.assert_allclose(result.detected,anomalous.coverage,atol=1e-12,rtol=0)


def scored(parents,sealed,out):
    from signalops.statistics import load_roster
    b = read(sealed/'receipt.json')
    replay = pd.read_pickle(checked(sealed/'decisions.pkl',b['files']['decisions.pkl']))
    totals = 0
    collected = []
    previous = None
    for name,methods in METHODS.items():
        src = ROOT.parent/parents[name]['run']/'stages'/name
        folder = src/'scored'
        rec = read(folder/'score.json')
        assert rec['protocol']==parents[name]['protocol'] and rec['quality']==sha(src/'quality-accepted.json')
        def file(f):
            return checked(folder/f,rec['files'][f])
        roster = load_roster(file('roster.csv'))
        if previous is not None:
            pd.testing.assert_frame_equal(previous,roster,check_exact=True)
        previous = roster
        labels = roster_check(roster)
        def primary(f):
            x = pd.read_pickle(file(f+'.pkl'))
            return x[x.uid.isin(labels.index)&x.method.isin(methods)&x.area.eq(10)&x.hot.eq(1)].copy()
        raw = primary('images')
        assert len(raw)==len(methods)*4*542
        assert raw[labels.columns].reset_index(drop=True).equals(labels.loc[raw.uid].reset_index(drop=True))
        one = replay[replay.method.isin(methods)]
        aligned = raw.merge(one,on=KEY,validate='one_to_one',suffixes=('','_blind'))
        assert len(aligned)==len(raw)==len(one)
        for k in POS+GATE:
            assert np.array_equal(aligned[k],aligned[k+'_blind'])
        regions = primary('regions')
        confirm_regions(regions,raw)
        totals += len(regions)
        collected.append(raw)
    scored = pd.concat(collected,ignore_index=True)
    parent = ROOT.parent/parents['ties']['run']/'stages/ties/scored'
    receipt = read(parent/'receipt.json')
    ties = pd.read_pickle(checked(parent/'images.pkl',receipt['files']['images.pkl']))
    table = scored.merge(ties[KEY+POS+['opened',*SELF,'expected']],on=KEY,suffixes=('','_rep'),
                         how='inner',validate='one_to_one')
    assert len(table)==len(replay)==len(scored)
    for k in POS+['opened']:
        assert np.array_equal(table[k],table[k+'_rep'])
    keep = table[table.kind.isin(['normal','tiny'])].copy()
    for k in SELF:
        np.testing.assert_allclose(keep[k],keep[k+'_rep'],atol=1e-12,rtol=0,equal_nan=True)
    assert len(keep)==378*40 and keep[keep.kind.eq('normal')][SELF+['expected']].isna().all().all()
    fields = KEY+['group','stratum','kind','category','light',*GATE,*SELF,'expected']
    keep[fields].to_pickle(out/'images.pkl')
    return dict(files={'images.pkl':sha(out/'images.pkl')},blind=sha(sealed/'receipt.json'),
                replayed=len(replay),regions=totals,used=len(keep),groups=62,normal=167,tiny=211)
