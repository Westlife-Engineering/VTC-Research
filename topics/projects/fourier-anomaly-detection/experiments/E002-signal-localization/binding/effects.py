"""Post-window paired estimates. Each rotation keeps its own complete decision and AP."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from signalops import statistics as st
from signalops.provenance import ARMS
from expansion.interpret import read_csv
from .catalog import K,READERS,METHODS

COMPACT = ['effects.csv','shift_means.csv','interference_windows.csv']
TINY = ['coverage','miss','first','gated_coverage','tiny_open']
EXTRA = {'false_open':'normal','gated_actual':'all'}
EPS = 1e-12


def rotations(k,v):
    return [f'K{k}perm{v}{s:02d}' for s in range(1,k)]


def derive(wide):
    """Construct a *mean endpoint* per image. Never construct a permutation heatmap."""
    out = {}
    for k in K:
        ctx = f'K{k}ctx'
        find = f'K{k}find'
        previous = {}
        for v in READERS:
            a = wide[ctx+'Ring'+v]
            z = wide[ctx+'Same'+v]
            b = wide[rotations(k,v)].mean(axis=1,skipna=False)
            for key,x,y in [('total',a,z),('binding',a,b),('shared',b,z)]:
                out[(key,k,v)] = x,y
                previous[key,v] = x-y
            np.testing.assert_allclose((a-z),(a-b)+(b-z),rtol=0,atol=5e-15)
        for alt in ['T','Rand']:
            for key in ('total','binding','shared'):
                out[(key+'_interaction',k,'F-'+alt)] = previous[key,'F'],previous[key,alt]
            # Factorial search × center terms, holding fixed the same two feature families.
            def search(v):
                return wide[find+'FRead'+v]-wide[find+alt+'Read'+v]
            out[('search_x_center',k,'F-'+alt)] = search('F'),search(alt)
    for mode in ['Sum','Fixed']:
        for old in ['IIncoherent','IFlip']:
            out[('chroma_x_cross',0,old+mode)] = (wide.FPhaseChromaSum-wide[old+'Chroma'+mode],
                                                    wide.Q11-wide[old])
    out[('chroma_x_lap',0,'Sum')] = (wide.FPhaseChromaSum-wide.FLapChromaSum,wide.Q11-wide.FLapEnergy)
    return out


def batch(args):
    arm,area,part,roster = args
    part['gated_coverage'] = part.opened * part.coverage
    part['tiny_open'] = part['false_open'] = part.opened
    part['gated_actual'] = part.opened * part.actual
    assert np.array_equal(part.opened,part.score>part.threshold)
    fields = ['coverage','miss'] if area!=10 else [*TINY,*EXTRA]
    records = []
    for metric in fields:
        scope = EXTRA.get(metric,'tiny')
        eligible = roster.kind.eq(scope) if scope!='all' else roster.kind.notna()
        wide = part.pivot(index='uid',columns='method',values=metric).loc[roster.index]
        assert not wide.loc[eligible].isna().any().any()
        for (effect,k,comparison),(x,y) in derive(wide).items():
            stats,weak = st.paired_metric(roster,x,y,eligible)
            delta = (x-y).where(eligible)
            by = delta.groupby([roster[t] for t in ('db','category','group')]).mean()
            cls = by.groupby(level=[0,1]).mean()
            libs = cls.groupby(level=0).mean()
            remove = cls.drop(('a2','vial')).groupby(level=0).mean().mean()
            assert abs(libs.mean()-stats['delta'])<1e-12
            assert len(by.dropna())==stats['paired_groups'] and stats['bootstrap_valid']==2000
            if scope=='tiny':
                assert stats['paired_groups']==212 and stats['paired_images']==388
                assert len(weak)==1 and weak[0]['category']=='vial'
                assert abs(remove-weak[0]['without_class_delta'])<1e-12
            records.append(dict(arm=arm,area=area,metric=metric,k=k,effect=effect,comparison=comparison,
                     a2=libs.a2,real=libs.real,without_vial=remove,**stats))
    return records


def estimates(images,out):
    fields = ['uid',*st.ROSTER_COLUMNS]
    roster = images[fields].drop_duplicates().set_index('uid',verify_integrity=True).sort_index()
    assert len(roster)==926
    parts = []
    for arm in ARMS:
        for area in (10,5,20):
            piece = images.loc[images.arm.eq(arm)&images.area.eq(area)&images.hot.eq(1)&images.method.isin(METHODS),
                              ['uid','method','coverage','miss','first','opened','actual','score','threshold']].copy()
            assert len(piece)==len(roster)*len(METHODS)
            parts.append((arm,area,piece,roster))
    with ProcessPoolExecutor(max_workers=12) as pool:
        table = pd.DataFrame([r for chunk in pool.map(batch,parts) for r in chunk])
    assert not table.duplicated(['arm','area','metric','k','effect','comparison']).any()
    assert len(table)==4*(len(TINY)+len(EXTRA)+4)*(2*(9+8)+5)
    table.to_csv(out/'effects.csv',index=False)
    return table


def means(out,effects):
    """Average per-shift, class-pooled exact AP after each individual full-quality run."""
    fields = [*TINY,*EXTRA,'ap']
    macro = read_csv(out/'macro_metrics.csv')
    data = macro.loc[macro.area.eq(10)&macro.hot.eq(1)].set_index(['arm','db','method'],verify_integrity=True).sort_index()
    use = effects.loc[effects.area.eq(10)&effects.effect.eq('binding')].set_index(
                ['arm','k','comparison','metric'],verify_integrity=True)
    rows = []
    for arm in ARMS:
        for db in ('a2','real','equal-db'):
            for k in K:
                for v in READERS:
                    subset = data.loc[(arm,db),fields]
                    values = subset.loc[rotations(k,v)]
                    assert values.shape==(k-1,len(fields)) and values.notna().all().all()
                    for key in fields:
                        a,b = subset.loc[f'K{k}ctxRing{v}',key],values[key].mean()
                        same = subset.loc[f'K{k}ctxSame{v}',key]
                        if key!='ap':
                            anchor = use.loc[arm,k,v,key]
                            assert abs((a-b)-anchor['delta' if db=='equal-db' else db])<1e-12
                        rows.append(dict(arm=arm,db=db,k=k,reader=v,metric=key,n=k-1,
                            ring=a,same=same,permuted=b,shift_sd=values[key].std(ddof=0),
                            shifts_below=int((values[key]<a-EPS).sum()),
                            shifts_above=int((values[key]>a+EPS).sum()),
                            shifts_tied=int(((values[key]-a).abs()<=EPS).sum())))
    pd.DataFrame(rows).to_csv(out/'shift_means.csv',index=False)


def phase_changes(images,regions,out):
    tiny = images.loc[images.kind.eq('tiny')&images.area.eq(10)&images.hot.eq(1)]
    main = regions.loc[regions.area.eq(10)&regions.hot.eq(1)&regions.uid.isin(tiny.uid)]
    rows = []
    for arm in ARMS:
        block = tiny.loc[tiny.arm.eq(arm)]
        meta = block.drop_duplicates('uid').set_index('uid')
        masks = main.loc[main.arm.eq(arm)]
        hits = masks.pivot(index=['uid','component'],columns='method',values='ge50')
        assert len(hits)==784 and len(meta)==388
        for base,others in [('Q11',['IIncoherent','IFlip','FLapEnergy']),
                ('FPhaseChromaSum',[f'I{v}Chroma{t}' for t in ('Sum','Fixed') for v in ('Incoherent','Flip')]
                                    +['Q11','Q06','FLapChromaSum'])]:
            def coords(m):
                a = block.loc[block.method.eq(m)].set_index('uid',verify_integrity=True).loc[meta.index]
                return a[['x1','y1','x2','y2']].to_numpy()
            original = coords(base)
            for c in others:
                other = coords(c)
                same = (original==other).all(1)
                swaps = (original==other[:,[2,3,0,1]]).all(1)
                assert not (same&swaps).any()
                identical = same|swaps
                diff = hits[base].astype(int)-hits[c].astype(int)
                assert not diff.loc[diff.index.get_level_values('uid').isin(meta.index[identical])].ne(0).any()
                gains = diff[diff.gt(0)].index.get_level_values('uid')
                losses = diff[diff.lt(0)].index.get_level_values('uid')
                rows.append(dict(arm=arm,method=base,control=c,images=len(meta),groups=meta.group.nunique(),
                    same_order=int(same.sum()),swapped=int(swaps.sum()),different_windows=int((~identical).sum()),
                    groups_moved=meta.loc[~identical,'group'].nunique(),regions=len(hits),gains=len(gains),
                    losses=len(losses),retained=int((hits[base].eq(1)&hits[c].eq(1)).sum()),
                    missed_both=int((hits[base].eq(0)&hits[c].eq(0)).sum()),
                    groups_gained=meta.loc[gains,'group'].nunique(),groups_lost=meta.loc[losses,'group'].nunique()))
    pd.DataFrame(rows).to_csv(out/'interference_windows.csv',index=False)
