"""Paired exploratory effects on a fixed D map. No resampling across detectors or scales."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from additional import resample
from signalops import statistics as st
from signalops.provenance import ARMS,checked,read,sha
from .grids import FIELDS,FOCAL,METHODS,PAIRS,RULES

METRICS = ('coverage','miss','gated_coverage','first')
EPS = st.EPSILON
PANEL = ['arm','method']
GROUP = ['db','category','group']


def per_image(data,roster):
    ids,p,v = data['ids'],data['positions'],data['hits']
    n = np.bincount(p,minlength=len(ids))
    assert np.array_equal(n>0,roster.loc[ids,'kind'].eq('tiny'))
    assert n.sum()==784 and (n>0).sum()==388 and v.shape==(784,len(RULES),2)
    pixels = data['pixels'][:,None]
    any_hit = v.sum(-1)>0
    half = 2*v.sum(-1)>=pixels
    def add(indicator):
        array = np.zeros((len(ids),len(RULES)),dtype=np.int64)
        np.add.at(array,p,indicator)
        return array
    denominator = np.maximum(n[:,None],1)
    coverage = add(half)/denominator
    results = dict(coverage=coverage,miss=(add(any_hit)==0).astype(float),
        gated_coverage=coverage*data['opened'][:,None],first=add(2*v[:,:,0]>=pixels)/denominator)
    panels = {}
    for metric,values in results.items():
        values[n==0] = np.nan
        panels[metric] = pd.DataFrame(values,index=pd.Index(ids,name='uid'),columns=RULES).reindex(roster.index)
    return panels,half


def breakdown(frame,roster):
    groups = frame.groupby([roster[k] for k in GROUP]).mean().dropna()
    classes = groups.groupby(level=['db','category']).mean()
    pooled = classes.groupby(level='db').mean()
    result = pd.DataFrame(dict(equal_db=pooled.mean(),a2=pooled.loc['a2'],real=pooled.loc['real']))
    for c in ('vial','fabric'):
        result['without_'+c] = classes.drop(c,level='category').groupby(level='db').mean().mean()
    return classes.T,result


def transitions(data,hit,i,j):
    pos = data['positions']
    a,b = data['idx'][:,i],data['idx'][:,j]
    same = np.all(a==b,axis=1)
    swapped = (a==b[:,::-1]).all(1)
    moved = ~(same|swapped)
    assert not (same&swapped).any() and not np.any((hit[:,i]!=hit[:,j])&~moved[pos])
    certain = ~data['ties'][:,[i,j]].any(1)
    tiny = np.bincount(pos,minlength=len(moved))>0
    old,new = hit[:,j],hit[:,i]
    gain,loss = new&~old,old&~new
    result = dict(changed=int(moved.sum()),swapped=int(swapped.sum()),tiny_changed=int((tiny&moved).sum()),
                  unique_changed=int((tiny&moved&certain).sum()),both=int((new&old).sum()),
                  neither=int((~new&~old).sum()),unique_domains=int(certain[pos].sum()))
    for prefix,mask in [('',np.ones(len(pos),bool)),('unique_',certain[pos]),('open_',data['opened'][pos]),
                        ('edge_',data['edge']),('slender_',data['slender']),('high_',data['high'])]:
        result[prefix+'gain'] = int((gain&mask).sum())
        result[prefix+'loss'] = int((loss&mask).sum())
    return result


def one(args):
    a,m,path,fp,roster = args
    with np.load(checked(path,fp),allow_pickle=False) as z:
        d = dict(z)
    design = resample.design(roster,'tiny')
    panels,hit = per_image(d,roster)
    alias = dict(arm=a,method=m)
    cls,summary,measure = [],{},{}
    for metric,frame in panels.items():
        levels,mean = breakdown(frame,roster)
        measure[metric] = mean
        for rule in RULES:
            for (db,c),value in levels.loc[rule].items():
                key = (rule,db,c)
                summary.setdefault(key,dict(**alias,rule=rule,db=db,category=c))[metric] = value
    cls.extend(summary.values())
    tiny = roster.kind.eq('tiny')
    sizes = np.bincount(d['positions'],minlength=len(d['ids']))
    diagnostics = pd.DataFrame(d['diag'],columns=FIELDS,index=d['ids']).reindex(roster.index)
    totals = []
    for subset in ('all','tiny','normal'):
        eligible = roster.kind.ne('') if subset=='all' else roster.kind.eq(subset)
        _,avg = breakdown(diagnostics.loc[eligible],roster)
        totals.append(dict(**alias,subset=subset,**avg.equal_db.to_dict()))
    raw = RULES.index('Raw_J')
    target = d['high']&d['strict']
    assert not np.any(hit[:,raw]&target)
    group = roster.loc[d['ids'][d['positions']],'group'].values
    metrics = []
    for i,r in enumerate(RULES):
        reclaimed = target&hit[:,i]
        record = dict(**alias,rule=r,**{metric:measure[metric].at[r,'equal_db'] for metric in METRICS},
            ties=int(d['ties'][:,i].sum()),tiny_ties=int(d['ties'][sizes>0,i].sum()),
            high=int(d['high'].sum()),strict_high=int(target.sum()),strict_groups=len(set(group[target])),
            recovered=int(reclaimed.sum()),recovered_groups=len(set(group[reclaimed])),
            lost_original=int((hit[:,raw]&~hit[:,i]).sum()),lost_high=int((hit[:,raw]&d['high']&~hit[:,i]).sum()),
            gained_original=int((~hit[:,raw]&hit[:,i]).sum()),covered=int(hit[:,i].sum()),
            edge=int(d['edge'].sum()),slender=int(d['slender'].sum()))
        metrics.append(record)
    pairs,detail,errors = [],[],[]
    stats = {}
    for x,y in PAIRS:
        i,j = RULES.index(x),RULES.index(y)
        stats[x,y] = dict(**alias,rule=x,control=y,**transitions(d,hit,i,j))
    for metric,frame in panels.items():
        batch = []
        for x,y in PAIRS:
            result,sens = st.paired_metric(roster,frame[x],frame[y],tiny)
            assert result['paired_images']==388 and result['paired_groups']==212 and result['bootstrap_valid']==2000
            assert len(sens)==1 and sens[0]['category']=='vial'
            diff = measure[metric].loc[x]-measure[metric].loc[y]
            assert abs(diff.equal_db-result['delta'])<EPS and abs(diff.without_vial-sens[0]['without_class_delta'])<EPS
            batch.append(dict(method=x,control=y,metric=metric,**result))
            detail.append(dict(**alias,rule=x,control=y,metric=metric,**result,
                               **diff.drop('equal_db').to_dict()))
            stat = stats[x,y]
            if metric=='coverage':
                stat.update(**result,**diff.drop('equal_db').to_dict())
            else:
                stat[metric] = result['delta']
        tidy = frame.reset_index().melt(id_vars=['uid'],var_name='method',value_name=metric)
        errors.append(resample.compare(tidy,roster,pd.DataFrame(batch),design))
    for r in stats.values():
        r['fixed_support'] = bool(r['status']=='eligible' and r['ci_low']>0 and r['change_groups']>=5
             and min(r[k] for k in ('a2','real','without_vial','without_fabric'))>EPS
             and r['miss']<=EPS and r['unique_gain']>r['unique_loss'])
        r['gated_support'] = r['fixed_support'] and r['gated_coverage']>EPS
        pairs.append(r)
    return metrics,cls,pairs,detail,totals,max(errors)


def analyze(stage,scored,out,workers):
    meta = read(stage/'scored/score.json')
    roster = st.load_roster(checked(stage/'scored/roster.csv',meta['files']['roster.csv']))
    files = read(scored/'receipt.json')['files']
    args = []
    for a in ARMS:
        for m in METHODS:
            f = a+'-'+m+'.npz'
            args.append((a,m,scored/f,files[f],roster))
    assert len(args)==len(files)
    with ProcessPoolExecutor(workers) as pool:
        *tables,errors = zip(*pool.map(one,args))
    results = {}
    panel = 4*len(METHODS)
    rows = dict(main=len(RULES),classes=7*len(RULES),contrasts=len(PAIRS),
                paired=len(PAIRS)*len(METRICS),spatial=3)
    for (label,n),values in zip(rows.items(),tables,strict=True):
        table = pd.DataFrame(v for block in values for v in block)
        assert len(table)==panel*n
        results[label] = table
    decision = results['contrasts'].groupby(PANEL+['rule']).agg(n_controls=('control','size'),
        fixed_all=('fixed_support','all'),gated_all=('gated_support','all'),
        least_gain=('delta','min'),largest_miss=('miss','max')).reset_index()
    for r in decision.itertuples():
        n,solver = r.rule.split('_')
        assert r.n_controls==len(FOCAL[n])+(solver=='J')
    decision['primary'] = decision.method.eq('Q11')&decision.rule.str.endswith('_J')
    assert decision.primary.sum()==8
    results['decision'] = decision
    prior = stage/'readout-score'
    old = read(prior/'receipt.json')
    effects = pd.read_csv(checked(prior/'effects.csv',old['files']['effects.csv']))
    check = results['main'].set_index([*PANEL,'rule'],verify_integrity=True)
    selected = effects[effects.method.isin(METHODS)&effects.rule.eq('joint')]
    fields = PANEL+['metric']
    assert not selected.duplicated(fields).any()
    assert set(selected[fields].itertuples(index=False,name=None))=={
        (a,m,t) for a in ARMS for m in METHODS for t in ('coverage','miss','gated_coverage')}
    for row in selected.itertuples():
        for name,value in [('Raw_G',row.opponent_mean),('Raw_J',row.candidate_mean)]:
            assert abs(check.at[(row.arm,row.method,name),row.metric]-value)<EPS
    for name,table in results.items():
        table.to_csv(out/(name+'.csv'),index=False)
    return dict(rows={k:len(v) for k,v in results.items()},bootstrap_error=max(errors),draws=2000,
                passed=int(decision[decision.primary].fixed_all.sum()),score=sha(scored/'receipt.json'),
                files={f.name:sha(f) for f in out.glob('*.csv')})
