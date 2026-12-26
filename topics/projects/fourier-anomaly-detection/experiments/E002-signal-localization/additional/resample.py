"""Second implementation of all twelve development contrasts, including gate-specific support.

Convert stratified bootstrap draws into a coefficient matrix. Each row weights groups
within a class, classes within a database and both databases equally. The same design
works for all complete pairs that have an identical eligibility mask. No GPU or P3 IO.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from signalops.provenance import ROOT,HERE,new_id,sha,t0,elapsed,read,write,digest
from expansion.interpret import read_csv
from .export import GPU,CPU,verified

STRATA = ['normal','tiny','other']
KEY = ['db','category','group']
N = 2000
EPS = 1e-12


def design(roster,scope):
    mask = roster.kind.notna() if scope=='all' else roster.kind.eq(scope)
    labels = roster.groupby(KEY).stratum.nunique()
    assert labels.eq(1).all()
    groups = roster.assign(eligible=mask,priority=roster.kind.map(STRATA.index)).groupby(KEY,sort=True).agg(
                   eligible=('eligible','sum'),priority=('priority','max'),fixed=('stratum','first')).reset_index()
    assert groups.priority.map(STRATA.__getitem__).equals(groups.fixed)
    usable = groups.eligible.gt(0).to_numpy()
    assert set(groups[usable].db)=={'real','a2'}
    classes = groups[usable].groupby('db').category.nunique().to_dict()
    assert min(classes.values())>=2
    weights = np.zeros((N+1,len(groups)),dtype=np.float64)
    rng = np.random.default_rng(42)
    for (db,cat),block in groups.groupby(['db','category']):
        ids = block.index.to_numpy()
        counter = np.zeros((N+1,len(ids)),dtype=np.int32)
        for level in range(3):
            which = np.flatnonzero(block.priority.to_numpy()==level)
            if not usable[ids[which]].any():
                continue
            width = len(which)
            idx = rng.choice(width,size=(N,width),replace=True)
            encoded = width*np.arange(N)[:,None]+idx
            counter[1:,which] = np.bincount(encoded.ravel(),minlength=N*width).reshape(N,width)
            counter[0,which] = 1
        counter[:,~usable[ids]] = 0
        valid = counter.sum(axis=1)
        assert (valid>0).all(), (scope,db,cat)
        weights[:,ids] = counter/valid[:,None]/(2*classes[db])
    np.testing.assert_allclose(weights.sum(axis=1),1,atol=2e-14,rtol=0)
    return mask,groups[usable].set_index(KEY).index,weights[:,usable]


def compare(data,labels,pairs,plan):
    mask,index,weights = plan
    m,c = pairs.method,pairs.control
    x = data.pivot(index='uid',columns='method',values=pairs.metric.iloc[0]).reindex(labels.index).loc[mask]
    assert np.isfinite(x.to_numpy()).all()
    avg = x.groupby([labels.loc[mask,k] for k in KEY]).mean().reindex(index)
    assert avg.index.equals(index) and not avg.isna().any().any()
    a,b = avg.loc[:,m].to_numpy(),avg.loc[:,c].to_numpy()
    diff = a-b
    values = weights@diff
    low,high = np.quantile(values[1:],[.025,.975],axis=0)
    errors = []
    def same(var,expected):
        observed = pairs[var].to_numpy()
        np.testing.assert_allclose(observed,expected,rtol=0,atol=3e-12,equal_nan=True,err_msg=var)
        if np.isfinite(observed).any():
            errors.append(float(np.nanmax(abs(observed-expected))))
    for prefix,delta in [('group',diff),('image',x.loc[:,m].to_numpy()-x.loc[:,c].to_numpy())]:
        same(prefix+'_increased',(delta>EPS).sum(axis=0))
        same(prefix+'_decreased',(delta<-EPS).sum(axis=0))
        same(prefix+'_tied',(abs(delta)<=EPS).sum(axis=0))
    same('candidate_mean',weights[0]@a)
    same('opponent_mean',weights[0]@b)
    same('delta',values[0])
    changed = (abs(diff)>EPS).sum(axis=0)
    same('change_groups',changed)
    full = (changed>=5)&(high-low>EPS)
    same('ci_low',np.where(full,low,np.nan))
    same('ci_high',np.where(full,high,np.nan))
    assert (pairs.status.eq('eligible').to_numpy()==full).all()
    assert pairs.bootstrap_valid.eq(N).all()
    for key,n in [('images',len(x)),('groups',len(avg))]:
        assert pairs['expected_'+key].eq(n).all() and pairs['paired_'+key].eq(n).all()
    return max(errors)


def replay(name):
    assert name in (*GPU,*CPU)
    start = t0()
    root = ROOT/'stages'/name
    lock = read(root/'lock.json')
    assert digest(lock['protocol'])==lock['hash']
    table = root/'tables'
    info = verified(table/'metrics.json',lock['hash'])
    source = root/'scored'
    assert info['input']==sha(source/'score.json')
    verified(source/'score.json',lock['hash'])
    pairs = read_csv(table/'paired.csv')
    assert not pairs.duplicated(['arm','area','method','control','metric']).any()
    images = pd.read_pickle(source/'images.pkl')
    both = set(pairs.method)|set(pairs.control)
    images = images[images.method.isin(both)&images.hot.eq(1)].copy()
    cols = [*KEY,'stratum','kind']
    labels = images[['uid',*cols]].drop_duplicates().set_index('uid',verify_integrity=True).sort_index()
    assert len(images)==len(labels)*len(both)*12
    assert not images.duplicated(['arm','area','method','uid']).any()
    assert np.array_equal(images.opened,images.score>images.threshold)
    assert set(labels.kind)<=set(STRATA)
    plans = {s:design(labels,s) for s in ('normal','tiny','all')}
    max_err = 0.
    for (arm,area),part in pairs.groupby(['arm','area']):
        data = images[images.arm.eq(arm)&images.area.eq(area)].copy()
        data['gated_coverage'] = data.coverage*data.opened
        data['gated_actual'] = data.actual*data.opened
        data['tiny_open'] = data['false_open'] = data.opened.astype(float)
        for metric,requested in part.groupby('metric'):
            eligibility = dict(gated_actual='all',false_open='normal').get(metric,'tiny')
            max_err = max(max_err,compare(data,labels,requested,plans[eligibility]))
    out = ROOT/'audits/support'/new_id()
    out.mkdir(parents=True)
    tally = pairs.groupby(['area','metric','status']).size().rename('comparisons').reset_index()
    tally.to_csv(out/'counts.csv',index=False)
    assert int(tally.comparisons.sum())==len(pairs)
    stats = dict(study=name,status='passed',protocol=lock['hash'],table=sha(table/'metrics.json'),
             input=info['input'],pair_rows=len(pairs),verified_intervals=int(pairs.status.eq('eligible').sum()),
             draws=N,max_error=max_err,source=sha(HERE/'additional/resample.py'),cmd=sys.argv,
             counts=sha(out/'counts.csv'),execution=elapsed(start))
    write(out/'receipt.json',stats)
    print(name,'audited',len(pairs),'contrasts',stats['verified_intervals'],'usable intervals',
          max_err,'max absolute difference',out,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('study',choices=(*GPU,*CPU))
    replay(p.parse_args().study)
