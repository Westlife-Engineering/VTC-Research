"""Replicate §2.6 BEMD before evaluating sifting on the remaining development groups."""
from __future__ import annotations
from collections import Counter
import sys

import numpy as np
import pandas as pd

from signalops import statistics as st
from signalops.dispatch import active
from signalops.pixels import sealed_predictions
from signalops.provenance import ROOT,ARMS,checked,read,write,sha,new_id,t0,elapsed,digest
from expansion.interpret import contrasts,read_csv
from expansion.tables import summary
from .runner import STUDY,BASE,configured,inputs,snapshot,PRECEDENT,SOURCE
from .catalog import CONTROLS,METHODS,PAIRS,PRIMARY,QUESTIONS,FIRST,SECOND,THIRD

PIXEL_PARENT = 'aa5f6cb616641918da403990f8b34e0a7cca70e053420c419ede0a3ce5760383'


def replay_ap():
    keys = ['db','category','arm','ref','method']
    def subset(path):
        p = read_csv(path)
        q = p[p.method.isin(CONTROLS)&p.ref.eq('main')]
        assert len(q)==len(CONTROLS)*7*4
        return q.set_index(keys,verify_integrity=True)[['ap','images','pixels','positive']].sort_index()
    old = subset(checked(BASE/'stages/P2b/scored/pixel.csv',PIXEL_PARENT))
    current = subset(STUDY/'scored/pixel.csv')
    pd.testing.assert_frame_equal(old,current,check_exact=True,check_dtype=False)
    return len(current)


def preceding():
    cert = read(checked(PRECEDENT/'quality-accepted.json',SOURCE['quality-accepted.json']))
    plan = read(checked(PRECEDENT/'quality-plan.json',cert['plan']))
    answers = {}
    for j in plan:
        if j['op']!='BEMD':
            continue
        folder = PRECEDENT.parents[1]/'tasks'/j['task']
        rec = read(checked(folder/'accepted.json',cert['tasks'][j['task']]))
        archive = folder/rec['attempt']
        checked(archive/'seal.json',rec['files']['seal.json'])
        req,rows = sealed_predictions(archive)
        assert digest(['quality',req])==j['task'] and req['arm']==j['arm']
        assert req['protocol']==cert['protocol'] and not req['reference']
        for row in rows:
            key = (req['arm'],row['uid'])
            assert key not in answers
            answers[key] = signature(row,'BEMD')
    assert len(answers)==(348+234)*4
    return answers


def signature(row,m):
    if 'scores' in row:
        return row['effective'],row['scores'][m]
    r = row['methods'][m]
    return row['effective'],r['score'],r['map_sha256'],r['empty'],r['windows']


def collect(jobs,images):
    prior = preceding()
    roster = images.drop_duplicates('uid').set_index('uid')[['group','kind','db','category']].to_dict('index')
    items,signatures = {},{}
    counts = Counter()
    for j in jobs:
        if j['op'] not in (FIRST[0],SECOND[0],THIRD[0]):
            continue
        req,preds = sealed_predictions(active(j))
        assert digest(['quality',req])==j['task'] and not req['reference']
        for row in preds:
            key = (req['arm'],row['uid'])
            info = items.setdefault(key,{})
            for field,value in row['meta']['diagnostics'].items():
                assert info.setdefault(field,value)==value, (field,key)
            for m in req['methods']:
                assert (key,m) not in signatures
                signatures[key,m] = signature(row,m)
            if j['op']=='BFull' and key in prior:
                assert signatures[key,'BFull']==prior.pop(key)
                counts['replayed_cal' if 'scores' in row else 'replayed_query'] += 1
    assert not prior and counts['replayed_query']==348*4 and counts['replayed_cal']==234*4
    assert len(items)==(926+234)*4 and len(signatures)==len(items)*15
    records = []
    config = read(ROOT/'meta/pool.json')
    cal = {u:dict(category=c,db=s['db'],group=u,kind='cal') for c,s in config.items() for u in s['cal']}
    for (a,u),d in items.items():
        key = (a,u)
        rec = dict(arm=a,uid=u,**(cal[u] if u in cal else roster[u]),**d)
        for field in ['b_fft_max_abs','b_fft_response_max_abs','b_phase_magnitude_max_rel',
                      *[f'b_{p}_reconstruction_max_abs' for p in ('one','full','tent','long')]]:
            assert 0<=d[field]<=1e-5,(field,d[field])
        assert 0<=d['b_phase_fallback_fraction']<=1+1e-5
        assert d['b_full_sift_limit']==any(d[f'b_full_m{i}_stop']=='sift_limit' for i in (1,2,3))
        if not d['b_full_sift_limit']:
            assert signatures[key,'BFull']==signatures[key,'BLong']
            counts['identical_off_limit'] += 1
        for x,tag in [('BLong','extended'),('BFft','roundtrip'),('BPhase','phase')]:
            left,right = signatures[key,'BFull'],signatures[key,x]
            if len(left)==5:
                rec[tag+'_hash_changed'] = left[2]!=right[2]
                rec[tag+'_windows_changed'] = left[-1][0][2:7]!=right[-1][0][2:7]
        records.append(rec)
    df = pd.DataFrame(records)
    assert len(df)==len(df.drop_duplicates(['arm','uid']))
    return df,dict(counts)


def paired_stops(diag):
    """Disjoint long solver outcomes, plus any-limit and per-mode counts that can overlap."""
    strata = ['arm','db','category','kind','b_full_sift_limit']
    rows = []
    for keys,g in diag.groupby(strata,dropna=False):
        censored = g.b_long_sift_limit
        missing = g.b_long_degenerate
        solved = g.b_long_converged.eq(True)
        assert solved.equals(~(censored|missing))
        windows = g.extended_windows_changed.dropna()
        assert len(windows)==(0 if keys[3]=='cal' else len(g))
        counts = dict(images=len(g),groups=g.group.nunique(),
            long_converged=int(solved.sum()),long_incomplete=int(missing.sum()),
            long_capped_complete=int((censored&~missing).sum()),long_capped=int(censored.sum()),
            windows_scored=len(windows),extended_windows_changed=int(windows.sum()))
        assert counts['long_converged']+counts['long_incomplete']+counts['long_capped_complete']==len(g)
        if not keys[-1]:
            assert not counts['extended_windows_changed'] and not counts['long_capped']
        for p in ('full','long'):
            for i in (1,2,3):
                prefix = f'{p}_m{i}_'
                stops = g['b_'+prefix+'stop'].value_counts()
                choices = ('tolerance','sift_limit','insufficient_extrema','empty_mode','not_run')
                assert set(stops.index)<=set(choices) and stops.sum()==len(g)
                counts.update({prefix+v:int(stops.get(v,0)) for v in choices})
        rows.append(dict(**dict(zip(strata,keys)),**counts))
    frame = pd.DataFrame(rows)
    assert frame.images.sum()==len(diag)
    return frame


def diagnostics(diag,images,out):
    paired_stops(diag).to_csv(out/'stops.csv',index=False)
    keys = ['arm','db','category','kind']
    stats = diag.groupby(keys).agg(images=('uid','size'),groups=('group','nunique'),
            capped=('b_full_sift_limit','sum'),long_capped=('b_long_sift_limit','sum'),
            full_iters=('b_full_iterations','mean'),long_iters=('b_long_iterations','mean'),
            incomplete=('b_full_degenerate','sum'),one_incomplete=('b_one_degenerate','sum'),
            extended_changed=('extended_windows_changed','sum'),phase_changed=('phase_windows_changed','sum'),
            roundtrip_changed=('roundtrip_windows_changed','sum'),roundtrip_map_changed=('roundtrip_hash_changed','sum'),
            fft_max_abs=('b_fft_max_abs','max'),response_max_abs=('b_fft_response_max_abs','max'),
            spectrum_max_rel=('b_phase_magnitude_max_rel','max'),fallback_fraction=('b_phase_fallback_fraction','mean'),
            fallback_max=('b_phase_fallback_fraction','max'))
    observed = diag.groupby(keys).extended_windows_changed.count()
    stats['windows_scored'] = observed
    for field in ('extended_changed','phase_changed','roundtrip_changed','roundtrip_map_changed'):
        stats[field] = stats[field].where(observed>0).astype('Int64')
    stats.reset_index().to_csv(out/'numerical.csv',index=False)
    dims = ['arm','uid','category','group','db']
    tiny = images[images.kind=='tiny']
    cols = ['coverage','miss']
    base = tiny[tiny.method.eq('BFull')][dims+cols].merge(
          diag[dims+['b_full_sift_limit']],on=dims,validate='one_to_one')
    assert len(base)==388*4
    base['capped_group'] = base.groupby(['arm','group']).b_full_sift_limit.transform('max')
    rows = []
    for other in ('BOne','BFirst','TentE','BLong','BFft','BPhase','Q19','BWhiteEach'):
        peer = tiny[tiny.method.eq(other)][dims+cols]
        joined = base.merge(peer,on=dims,validate='one_to_one',suffixes=('','_c'))
        assert len(joined)==len(peer)==len(base)
        joined['delta'] = joined.coverage-joined.coverage_c
        joined['miss_delta'] = joined.miss-joined.miss_c
        joined['gain'],joined['loss'] = joined.delta.gt(1e-12),joined.delta.lt(-1e-12)
        for axis in ['b_full_sift_limit','capped_group']:
            k = ['arm','db','category',axis]
            count = joined.groupby(k).agg(images=('uid','size'),groups=('group','nunique'),gain=('gain','sum'),loss=('loss','sum'))
            vals = joined.groupby(k+['group'])[['coverage','coverage_c','delta','miss_delta']].mean().groupby(k).mean()
            rows.append(count.join(vals).reset_index().rename(columns={axis:'capped'}).assign(
                        axis=axis,method='BFull',control=other))
    pd.concat(rows,ignore_index=True).to_csv(out/'capped.csv',index=False)


def classify(r,weak,sides,miss):
    return bool(r['status']=='eligible' and r['ci_low']>0 and min(sides.values())>1e-12
                and all(t['without_class_delta']>1e-12 for t in weak) and miss<=1e-12)


def panel_effects(images,out):
    original = read_csv(checked(PRECEDENT/'scored/roster.csv',SOURCE['scored/roster.csv']))
    roster = images.drop_duplicates('uid').set_index('uid')[list(st.ROSTER_COLUMNS)].sort_index()
    left = ~roster.group.isin(original.group)
    assert set(roster.index[~left])==set(original.uid)
    assert left.sum()==578 and roster[left].group.nunique()==374
    tiny = roster[left&roster.kind.eq('tiny')]
    assert len(tiny)==213 and tiny.group.nunique()==163 and tiny.regions.sum()==340
    assert tiny.groupby('category').group.nunique().to_dict()==dict(fabric=6,rice=4,bottle_cap=54,mint=44,usb_adaptor=55)
    records,summary_rows,interactions = [],[],[]
    for arm in ARMS:
        view = images[images.arm.eq(arm)]
        pivot = {name:view.pivot(index='uid',columns='method',values=name).loc[roster.index]
                 for name in ('coverage','miss')}
        assert all(len(v)==926 for v in pivot.values())
        for scope,units in [('full',roster),('remaining',roster[left])]:
            target = units.kind.eq('tiny')
            p,q = [pivot[m].loc[units.index] for m in ('coverage','miss')]
            if scope=='remaining':
                for method in METHODS:
                    by = units.loc[target,['db','category','group']].copy()
                    by['coverage'],by['miss'] = p[method],q[method]
                    grouped = by.groupby(['db','category','group'])[['coverage','miss']].mean()
                    agg = grouped.groupby(['db','category']).mean()
                    for db,c in agg.index:
                        summary_rows.append(dict(arm=arm,method=method,db=db,category=c,
                              groups=len(grouped.loc[(db,c)]),images=int(by.category.eq(c).sum()),
                              coverage=agg.loc[(db,c),'coverage'],miss=agg.loc[(db,c),'miss']))
            for method,control in PAIRS:
                if scope=='full':
                    continue
                r,w = st.paired_metric(units,p[method],p[control],target)
                miss,_ = st.paired_metric(units,q[method],q[control],target)
                g = units.loc[target,['db','category','group']].copy()
                g['effect'] = p[method]-p[control]
                sides = g.groupby(['db','category','group']).effect.mean().groupby(['db','category']).mean().groupby('db').mean().to_dict()
                assert len(w)==1 and w[0]['category']=='rice' and w[0]['paired_groups']==4
                assert set(sides)=={'a2','real'} and abs(sum(sides.values())/2-r['delta'])<1e-12
                assert r['bootstrap_valid']==miss['bootstrap_valid']==2000
                records.append(dict(arm=arm,method=method,control=control,**r,**sides,without_rice=w[0]['without_class_delta'],
                           miss=miss['delta'],miss_lo=miss['ci_low'],miss_hi=miss['ci_high'],
                           fixed_support=classify(r,w,sides,miss['delta'])))
            for metric,tab in [('coverage',p),('miss',q)]:
                a = tab.BFull-tab.BOne
                b = tab.BFullAbs-tab.BOneAbs
                interaction,_ = st.paired_metric(units,a,b,target)
                interactions.append(dict(scope=scope,arm=arm,metric=metric,**interaction))
    remaining = pd.DataFrame(records)
    assert len(remaining)==4*len(PAIRS)
    remaining.to_csv(out/'remaining.csv',index=False)
    pd.DataFrame(summary_rows).to_csv(out/'remaining_classes.csv',index=False)
    pd.DataFrame(interactions).to_csv(out/'interactions.csv',index=False)
    return remaining.set_index(['arm','method','control'],verify_integrity=True).sort_index()


def decisions(full,left,out):
    rows = []
    for arm in ARMS:
        for question,(m,controls) in QUESTIONS.items():
            all_full = [full.loc[(arm,m,c)] for c in controls]
            all_left = [left.loc[(arm,m,c)] for c in controls]
            a,b = [all(r.fixed_support for r in group) for group in [all_full,all_left]]
            rows.append(dict(arm=arm,question=question,method=m,controls=len(controls),
                  worst_full=min(r.delta for r in all_full),worst_remaining=min(r.delta for r in all_left),
                  full=a,remaining=b,both=a and b))
    table = pd.DataFrame(rows)
    mask = table.question.isin(['mode_phase','native_mode_phase'])
    combined = table[mask].groupby('arm').both.all()
    table['phase_both_controls'] = table.arm.map(combined).where(mask)
    table.to_csv(out/'questions.csv',index=False)


def main():
    start = t0()
    source = snapshot(new_id())
    with configured() as runtime:
        cert = runtime.require('quality')
        tasks = runtime.plans('quality')
    assert read(STUDY/'scored/score.json')['protocol']==cert['protocol']
    exact = replay_ap()
    images = summary(STUDY,inputs()[0],dict.fromkeys(METHODS,'Q'),PAIRS,METHODS)
    out = STUDY/'tables'
    paired,_ = contrasts(out,PRIMARY)
    items,replayed = collect(tasks,images)
    diagnostics(items,images,out)
    remaining = panel_effects(images,out)
    decisions(paired,remaining,out)
    files = {p.name:sha(p) for p in sorted(out.glob('*.csv'))}
    write(out/'metrics.json',dict(files=files,execution=elapsed(start),cmd=sys.argv,
          protocol=cert['protocol'],input=sha(STUDY/'scored/score.json'),source=source,
          parent_pixel=PIXEL_PARENT,exact_ap=exact,precedent=replayed))
    print('sifting verified',replayed,'paired',len(paired),'remaining',len(remaining),elapsed(start))


if __name__=='__main__':
    main()
