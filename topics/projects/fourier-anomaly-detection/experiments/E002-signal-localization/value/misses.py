"""Model alarm misses and signal localization are separate events.

Preserve the published weak-stratum rule. Do not impute ungated half-hit
image counts or conflate missed alarms with missed model windows.
"""
from __future__ import annotations

from statistics import fmean
from . import model

SOURCES=[model._E2/'cross-weights'/(s+'-tiny_by_model_detection.csv.gz') for s in model._CROSS]


def partition(row,observed,weights):
    out=dict(stage=row['stage'],arm=row['arm'],method=row['method'],db=row['db'],category=row['category'],
             model_missed_images=row['model_tiny_missed'],contact_images=row['contact_on_model_misses'])
    if not observed:
        assert not out['model_missed_images'] and not out['contact_images'] and not weights
        return dict(**out,groups=0,regions=0,support='empty',ungated_half_coverage=None)
    assert observed['groups']==weights['groups'] and observed['images']==weights['images']
    n,g=int(weights['images']),int(weights['groups'])
    assert out['model_missed_images']==n and n-int(observed['signal_fully_missed_images'])==out['contact_images']
    assert 0<=g<=n and bool(g)==bool(n)
    rate=weights['signal_half_coverage_group']
    if g>=5:
        assert weights['support']=='descriptive' and 0<=float(rate)<=1
        model._same(observed['signal_half_coverage'],rate,'model misses')
    else:
        assert not rate and weights['support']==('counts-only' if n else 'empty')
    return dict(**out,groups=g,regions=int(observed['regions']),support=weights['support'],
                ungated_half_coverage=float(rate) if rate else None)


def build(classes):
    rows=[]
    for index,(stage,base) in enumerate(model._CROSS.items()):
        def by_key(source):
            return model._index((r for r in model._read(source)
                 if r['comparison']=='fixed_model_M' and r['ref']=='main' and r['model_detection']=='missed'),
                 'arm','method','db','category')
        a=by_key(base/'tiny_by_model_detection.csv.gz')
        b=by_key(SOURCES[index])
        assert set(a)==set(b)
        for r in classes:
            if r['stage']==stage:
                k=tuple(r[x] for x in ('arm','method','db','category'))
                rows.append(partition(r,a.pop(k,None),b.pop(k,None)))
        assert not a and not b
    totals=[]
    for s,arm,m in sorted({(r['stage'],r['arm'],r['method']) for r in rows}):
        panel=[r for r in rows if (r['stage'],r['arm'],r['method'])==(s,arm,m)]
        assert len(panel)==7
        supported=[r for r in panel if r['support']=='descriptive']
        def rates(db):
            vals=[r['ungated_half_coverage'] for r in supported if r['db']==db]
            return (len(vals),fmean(vals) if vals else None)
        ka,ra=rates('a2')
        kr,rr=rates('real')
        totals.append(dict(stage=s,arm=arm,method=m,model_missed_images=sum(p['model_missed_images'] for p in panel),
                contact_images=sum(p['contact_images'] for p in panel),eligible_classes=len(supported),
                eligible_images=sum(r['model_missed_images'] for r in supported),
                eligible_contact_images=sum(r['contact_images'] for r in supported),
                eligible_groups=sum(r['groups'] for r in supported),a2_classes=ka,real_classes=kr,
                a2_half=ra,real_half=rr,equal_half=(ra+rr)/2 if ka and kr else None))
    return dict(missed_classes=rows,missed=totals)
