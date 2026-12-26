"""Verify the frozen P3 join after receipt of E001. No development operators enter this path."""
from __future__ import annotations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from signalops.provenance import ROOT,ARMS,checked,read,sha,write,new_id,elapsed,t0
from signalops.prepare import PARENT
from signalops.cross import JOINT,TRANSITION
from .prepare import BASE,ANCHOR,archive,purpose,snapshot

STAGE = ROOT/'stages/P3'
CROSS = STAGE/'cross'
KEY = ['arm','method','ref']
CLASSES = [*KEY,'db','category']
LOCATION = list(JOINT.values())
COVER = ['signal_coverage','model_coverage',*LOCATION,'signal_miss','model_miss']


def closure():
    purpose(ROOT,True)
    lock = read(STAGE/'imported.json')
    assert lock['archive']==ANCHOR and lock['base']==BASE.name
    original = archive()
    for name,h in lock['imported'].items():
        assert h==original[name]
        checked(ROOT/name,h)
    checked(PARENT/'P3/accepted.json',lock['parent'])
    accepted = read(STAGE/'accepted.json')
    rec = read(CROSS/'cross.json')
    assert rec['status']=='passed' and rec['stage']=='P3'
    assert rec['score_sha256']==accepted['metrics']['score']==original['stages/P3/scored/score.json']
    assert rec['parent']['trace']['acceptance_sha256']==lock['parent']
    assert rec['parent']['versions']['parent_run']==PARENT.name
    assert rec['parent']['versions']['e002_run']==ROOT.name
    assert not rec['e002_issues'] and not any('conflict' in k or 'duplicate' in k for k in rec['e001_issues'])
    for k,h in rec['files'].items():
        checked(CROSS/k,h)
    return rec


def pooled(images,regions):
    v = images.loc[images.kind.eq('tiny')&images.spatial_success].copy()
    attrs = [*CLASSES,'group','uid']
    assert not v.duplicated(attrs).any()
    raw = regions[regions.kind.eq('tiny')].copy()
    assert not raw.duplicated(attrs+['component']).any()
    assert raw.location.isin(LOCATION).all()
    for k in LOCATION:
        raw[k] = raw.location.eq(k).astype(float)
    raw['signal_coverage'] = (2*raw.covered>=raw.pixels).astype(float)
    raw['model_coverage'] = (2*raw.model_covered>=raw.pixels).astype(float)
    assert (raw.signal_coverage==raw.both+raw.signal_only).all()
    assert (raw.model_coverage==raw.both+raw.model_only).all()
    per_image = raw.groupby(attrs)[['signal_coverage','model_coverage',*LOCATION]].mean()
    per_image['components'] = raw.groupby(attrs).size()
    per_image['signal_miss'] = raw.groupby(attrs).covered.sum().eq(0).astype(float)
    per_image['model_miss'] = raw.groupby(attrs).model_covered.sum().eq(0).astype(float)
    reference = v.set_index(attrs,verify_integrity=True).sort_index()
    assert per_image.index.equals(reference.index)
    for x,y in [('components','regions'),('signal_miss','miss'),('model_miss','model_miss'),
                ('signal_coverage','coverage'),('model_coverage','model_coverage')]:
        np.testing.assert_allclose(per_image[x],reference[y],rtol=0,atol=1e-14)
    cl = per_image[COVER].groupby(CLASSES+['group']).mean().groupby(CLASSES).mean()
    db = cl.groupby(KEY+['db']).mean()
    full = db.groupby(KEY).mean().where(db.groupby(KEY).count().eq(2))
    full['db'] = 'equal-db'
    stats = pd.concat([db.reset_index(),full.reset_index()],ignore_index=True)
    assert np.allclose(stats[LOCATION].sum(axis=1,min_count=4).dropna(),1,rtol=0,atol=1e-12)
    parts = []
    for names in (KEY+['db'],KEY):
        by = raw.groupby(names)
        counts = by[LOCATION].sum().astype(int).add_prefix('regions_')
        info = by.agg(regions=('uid','size'),images=('uid','nunique'),groups=('group','nunique'),
                classes=('category','nunique'),model_peak_on_defect=('model_peak_here','sum'),
                signal_same_peak=('same_defect_as_model_peak','sum'))
        assert counts.sum(axis=1).equals(info.regions)
        result = info.join(counts).reset_index()
        if 'db' not in names:
            result['db'] = 'equal-db'
        parts.append(result)
    result = stats.merge(pd.concat(parts,ignore_index=True),on=[*KEY,'db'],validate='one_to_one')
    assert len(result)==len(stats)
    return result,cl.reset_index()


def availability(images):
    eligible = images.loc[images.kind.eq('tiny')&images.joint_success&images.model_opened.notna()]
    transitions = pd.read_pickle(CROSS/'transitions_detail.pkl')
    index = []
    for lo,hi in zip(ARMS,ARMS[1:]):
        for m in sorted(images.method.unique()):
            both = eligible[eligible.method.eq(m)]
            a = both[both.arm.eq(lo)].set_index('uid',verify_integrity=True)
            b = both[both.arm.eq(hi)].set_index('uid',verify_integrity=True)
            matches = a.index.intersection(b.index)
            row = dict(method=m,low=lo,high=hi,low_images=len(a),high_images=len(b),
                       common_images=len(matches),common_groups=a.loc[matches,'group'].nunique())
            if not len(matches):
                index.append(row)
                continue
            change = transitions.loc[transitions.low.eq(lo)&transitions.high.eq(hi)&transitions.method.eq(m)]
            change = change.set_index('uid',verify_integrity=True)
            assert set(change.index)==set(matches)
            change = change.loc[matches]
            assert a.loc[matches,'group'].equals(b.loc[matches,'group'])
            expected = a.loc[matches,'model_opened']+2*b.loc[matches,'model_opened']
            assert change.transition.equals(expected.map(TRANSITION))
            np.testing.assert_allclose(change.coverage_delta,b.loc[matches,'coverage']-a.loc[matches,'coverage'])
            row.update({k:int(change.transition.eq(k).sum()) for k in TRANSITION.values()})
            index.append(row)
    assert sum(r['common_images'] for r in index)==len(transitions)
    return pd.DataFrame(index)


def main():
    start = t0()
    rec = closure()
    source = snapshot(new_id())
    out = STAGE/'verified'
    out.mkdir(exist_ok=True)
    all_images = pd.read_pickle(CROSS/'images.pkl')
    all_regions = pd.read_pickle(CROSS/'regions.pkl')
    assert rec['image_pairs']==len(all_images) and rec['joint_success']==all_images.joint_success.sum()
    assert rec['region_pairs']==len(all_regions) and rec['spatial_pairs']==all_images.spatial_success.sum()
    assert not all_images.duplicated([*KEY,'comparison','uid']).any()
    images = all_images[all_images.comparison.eq('fixed_model_M')]
    regions = all_regions[all_regions.comparison.eq('fixed_model_M')]
    assert len(images)==rec['expected_signal'] and images.ref.eq('main').all()
    assert images.model_scale.eq('M').all() and images.model_role.eq('ref').all()
    paired = all_images[all_images.comparison.eq('matched_scale')]
    assert (paired.arm==paired.model_scale).all() and paired.method.str.startswith('R').all()
    tables = {}
    tables['spatial'],tables['spatial_classes'] = pooled(images,regions)
    tables['availability'] = availability(images)
    audit = pd.read_csv(CROSS/'audit.csv')
    assert audit.planned.sum()==len(all_images) and audit.jointly_successful.sum()==rec['joint_success']
    assert (audit.planned==audit.jointly_successful+audit.signal_only+audit.model_only+audit.both_failed).all()
    for filename,table in tables.items():
        table.to_csv(out/(filename+'.csv'),index=False)
    files = {p.name:sha(p) for p in sorted(out.glob('*.csv'))}
    result = dict(status='passed',source=source,anchor=ANCHOR,record=sha(CROSS/'cross.json'),
             files=files,raw_files=rec['files'],parent=rec['parent']['trace'],cmd=sys.argv,
             execution=elapsed(start),counts={k:rec[k] for k in ['expected_signal','image_pairs','joint_success',
             'spatial_pairs','region_pairs','e002_issues','e001_issues','model_status_counts','signal_status_counts']})
    write(out/'receipt.json',result)
    print('frozen P3 joint evidence verified',result['counts'],flush=True)


if __name__=='__main__':
    main()
