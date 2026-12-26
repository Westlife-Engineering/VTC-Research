"""Independent reconciliation of closed development results. No candidate selection."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import argparse
import sys
import math

import numpy as np
import pandas as pd

from signalops.audit import resample
from signalops.provenance import ROOT,HERE,checked,sha,read,write,elapsed,t0,new_id
from expansion.interpret import read_csv
from .export import GPU,CPU,methods,verified


def endpoints(images,regions,classes,macro):
    eligibility = images.kind.eq('tiny')
    subset = images[eligibility]
    key = ['arm','method','uid']
    assert not images.duplicated(key).any()
    reg = regions[regions.uid.isin(subset.uid)&regions.method.isin(images.method)&regions.area.eq(10)]
    assert reg.draws.eq(1).all() and reg.hot.eq(1).all()
    assert not reg.duplicated([*key,'component']).any()
    pairs = reg.assign(reached=(2*reg.covered>=reg.pixels).astype(float),
                       first_hit=(2*reg.first_covered>=reg.pixels).astype(float),
                       untouched_flag=(reg.covered==0).astype(float))
    records = pairs.groupby(key).agg(coverage=('reached','mean'),first=('first_hit','mean'),
                 region_miss=('untouched_flag','mean'),visible=('covered','sum'),pixels=('pixels','sum'))
    records['miss'] = records.visible.eq(0).astype(float)
    records['weighted'] = records.visible/records.pixels
    expected = subset.set_index(key,verify_integrity=True).sort_index()
    assert records.index.equals(expected.index)
    for field in ['coverage','miss','region_miss','pixels','first','weighted']:
        np.testing.assert_allclose(records[field],expected[field],rtol=0,atol=1e-13)
    assert np.array_equal(images.opened,images.score>images.threshold)
    quality = images.copy()
    names = ['coverage','first','miss','region_miss','weighted']
    quality.loc[~eligibility,names] = np.nan
    quality['gated_coverage'] = quality.opened*quality.coverage
    quality['gated_actual'] = quality.actual*quality.opened
    quality['false_open'] = quality.opened.where(quality.kind=='normal')
    quality['tiny_open'] = quality.opened.where(eligibility)
    names += ['actual','gated_coverage','gated_actual','false_open','tiny_open']
    k = ['arm','method','db','category']
    c = quality.groupby(k+['group'])[names].mean().groupby(k).mean()
    d = c.groupby(k[:-1]).mean()
    all_db = d.groupby(k[:2]).mean()
    def align(df,index):
        filt = df.method.isin(images.method)&df.hot.eq(1)&df.area.eq(10)
        return df[filt].set_index(index,verify_integrity=True).sort_index()[names]
    for p,q in [(c,align(classes,k)),(d,align(macro[macro.db!='equal-db'],k[:-1])),
                (all_db,align(macro[macro.db=='equal-db'],k[:2]))]:
        assert p.index.equals(q.index)
        np.testing.assert_allclose(p.values,q.values,rtol=0,atol=2e-12)
    return dict(columns=names,class_rows=len(c),image_rows=len(images),tiny_regions=len(reg),macro_rows=len(d)+len(all_db))


def check_paired(args):
    arm,frame,contrasts = args
    roster = frame.drop_duplicates('uid').set_index('uid')[['db','category','group','kind','stratum']].sort_index()
    coverage = frame.pivot(index='uid',columns='method',values='coverage').reindex(roster.index)
    missing = frame.pivot(index='uid',columns='method',values='miss').reindex(roster.index)
    results = []
    for c in contrasts.itertuples():
        assert c.arm==arm
        assertions = {}
        for metric,tab,pt,lo,hi in [('coverage',coverage,c.delta,c.ci_low,c.ci_high),
                                     ('miss',missing,c.miss,c.miss_lo,c.miss_hi)]:
            roster['v'] = (tab[c.method]-tab[c.control]).where(roster.kind.eq('tiny'))
            mean,n,valid,percentile = resample(roster,'v')
            assert valid==2000 and abs(mean()-pt)<2e-12
            if metric=='coverage':
                assert n==c.change_groups and abs(mean(('a2','vial'))-c.without_vial)<2e-12
            bounds = [percentile(p) for p in (.025,.975)]
            eligible = bool(n>=5 and bounds[1]-bounds[0]>1e-12)
            if eligible:
                np.testing.assert_allclose(bounds,[lo,hi],rtol=0,atol=2e-12)
            else:
                assert math.isnan(lo) and math.isnan(hi)
            assertions[metric] = dict(delta=mean(),changed=n,interval=eligible,valid=valid)
        results.append(dict(arm=arm,method=c.method,control=c.control,**assertions))
    return results


def audit(name):
    start = t0()
    study = ROOT/'stages'/name
    lock = read(study/'lock.json')
    meta = verified(study/'tables/metrics.json',lock['hash'])
    assert meta['input']==sha(study/'scored/score.json')
    verified(study/'scored/score.json',lock['hash'])
    if name=='extension':
        extra = verified(study/'interpretation/receipt.json',lock['hash'])
        assert extra['tables']==sha(study/'tables/metrics.json')
    folder = study/('interpretation' if name=='extension' else 'tables')
    methods_used,_ = methods(name)
    images = pd.read_pickle(study/'scored/images.pkl')
    img = images.loc[images.area.eq(10)&images.hot.eq(1)&images.method.isin(methods_used)].copy()
    del images
    fields = endpoints(img,pd.read_pickle(study/'scored/regions.pkl'),read_csv(study/'tables/class_metrics.csv'),
                       read_csv(study/'tables/macro_metrics.csv'))
    data = read_csv(folder/'contrasts.csv')
    # Recompute all paired 10% comparisons independently, including unfavorable controls.
    assert set(data.arm)==set('LMHN')
    args = []
    for arm,q in data.groupby('arm'):
        view = img.loc[img.arm.eq(arm),['db','category','group','kind','stratum','uid','method','coverage','miss']]
        for i in range(0,len(q),45):
            args.append((arm,view,q.iloc[i:i+45]))
    with ProcessPoolExecutor(max_workers=min(12,len(args))) as pool:
        results = [r for chunk in pool.map(check_paired,args) for r in chunk]
    assert len(results)==len(data)
    folder_audit = ROOT/'audits'/name/new_id()
    write(folder_audit/'pairs.json',results)
    receipt = dict(status='passed',study=name,protocol=lock['hash'],metrics=sha(study/'tables/metrics.json'),
             source=sha(HERE/'additional/audit.py'),replay=sha(HERE/'signalops/audit.py'),
             totals=fields,pairs=len(results),endpoints=2*len(results),resamples=2000,
             output=str(folder_audit/'pairs.json'),sha256=sha(folder_audit/'pairs.json'),
             cmd=sys.argv,execution=elapsed(start))
    write(folder_audit/'receipt.json',receipt)
    print('verified',name,fields,len(results),'paired contrasts',receipt['execution'],folder_audit)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('study',choices=(*GPU,*CPU))
    audit(parser.parse_args().study)
