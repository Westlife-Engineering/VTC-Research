"""Evaluate the locked development contrasts. Never load P3 scores or rank across arms."""
from __future__ import annotations
import sys

import numpy as np
import pandas as pd

from signalops import statistics as st
from signalops.provenance import ARMS,checked,read,write,sha,new_id,t0,elapsed
from expansion.interpret import contrasts,read_csv
from expansion.tables import summary
from .runner import STUDY,BASE,inputs,require,plans,snapshot
from .catalog import CONTROLS,METHODS,PAIRS,PRIMARY
from .placement import FUSIONS

PIXEL_PARENT = 'aa5f6cb616641918da403990f8b34e0a7cca70e053420c419ede0a3ce5760383'


def replay_ap():
    fields = ['db','category','arm','ref','method']
    def subset(path):
        p = read_csv(path)
        q = p[p.method.isin(CONTROLS)&p.ref.eq('main')]
        assert len(q)==len(CONTROLS)*7*4
        return q.set_index(fields,verify_integrity=True)[['ap','images','pixels','positive']].sort_index()
    before = subset(checked(BASE/'stages/P2b/scored/pixel.csv',PIXEL_PARENT))
    after = subset(STUDY/'scored/pixel.csv')
    pd.testing.assert_frame_equal(before,after,check_exact=True,check_dtype=False)
    return len(after)


def factorial_pairs():
    pairs = {
        'band_balance_x_flatten':('Q11','FBandFlat','FBandBalance','FRawMasked'),
        'window_bands_x_whitening':('FPowerBandsPhase','FPowerBands','FPowerTotalPhase','FPowerTotal'),
        'LR_first_x_phase':('FLRThenPhase','FLREnergy','Q11','FRawMasked'),
        'phase_first_x_LR':('FPhaseThenLR','Q11','FLREnergy','FRawMasked'),
        'chromatic_x_whitening':('FColorSeparate','FColorRaw','Q11','Q11_original'),
        'add_luma_x_separate_whitening':('FColorSeparate','FChromaPhase','FColorRaw','FChromaRaw'),
    }
    for b in ('Graph','Chroma'):
        pairs['fusion_'+b+'_x_phase'] = ('FPhase'+b+'Product','FPhase'+b+'Sum','FLap'+b+'Product','FLap'+b+'Sum')
    for k in (4,16):
        for label,methods in {
            'alignment_x_bands':('RingF','SameF','RingT','SameT'),
            'alignment_x_order':('RingF','SameF','RingRand','SameRand'),
            'center_color_x_bands':('RingJoint','RingF','RingTC','RingT'),
            'center_color_x_order':('RingJoint','RingF','RingRandC','RingRand')
        }.items():
            pairs[f'K{k}_'+label] = tuple(f'K{k}ctx'+m for m in methods)
    return pairs


def effects(images,out):
    """Diagnostic second differences. Interactions are descriptive, with no change to PRIMARY."""
    terms = factorial_pairs()
    roster = images.drop_duplicates('uid').set_index('uid')[list(st.ROSTER_COLUMNS)].sort_index()
    tiny = roster.kind.eq('tiny')
    rows = []
    for arm in ARMS:
        frame = images[images.arm.eq(arm)]
        for metric in ['coverage','miss']:
            wide = frame.pivot(index='uid',columns='method',values=metric).loc[roster.index]
            for k,(a,b,c,d) in terms.items():
                assert len({METHODS[m]['k'] for m in (a,b,c,d)})==1
                v = wide[a]-wide[b]
                w = wide[c]-wide[d]
                rec,weak = st.paired_metric(roster,v,w,tiny)
                assert rec['paired_groups']==212 and rec['paired_images']==388
                assert len(weak)==1 and weak[0]['category']=='vial'
                rows.append(dict(arm=arm,metric=metric,interaction=k,a=a,b=b,c=c,d=d,
                                 without_vial=weak[0]['without_class_delta'],**rec))
    pd.DataFrame(rows).to_csv(out/'interactions.csv',index=False)


def fusion(regions,images,out):
    """Count actual retained, gained and lost components relative to both source methods."""
    metadata = images[images.kind.eq('tiny')].drop_duplicates('uid').set_index('uid')
    ids = metadata.index
    restrict = regions[regions.uid.isin(ids)&regions.area.eq(10)&regions.hot.eq(1)]
    records = []
    for arm in ARMS:
        reg = restrict[restrict.arm.eq(arm)]
        wide = reg.pivot(index=['uid','component'],columns='method',values='ge50')
        assert len(wide)==784 and set(wide.index.get_level_values('uid'))==set(ids)
        for m,(a,b,mode) in FUSIONS.items():
            parts = wide[[a,b,m]].copy()
            assert parts.isin([0,1]).all().all()
            joined = parts.reset_index().merge(metadata[['db','category','group']],on='uid',validate='many_to_one')
            joined['source'] = (joined[a]+2*joined[b]).astype(int)
            for code,label in enumerate(['neither','first_only','second_only','both']):
                piece = joined[joined.source.eq(code)]
                n = len(piece)
                hit = int(piece[m].sum())
                records.append(dict(arm=arm,method=m,source_a=a,source_b=b,rule=mode,
                                   status=label,regions=n,images=piece.uid.nunique(),
                                   groups=piece.group.nunique(),covered=hit,missed=n-hit,
                                   first_gained=hit if not code&1 else 0,
                                   first_lost=n-hit if code&1 else 0,
                                   second_gained=hit if not code&2 else 0,
                                   second_lost=n-hit if code&2 else 0))
    report = pd.DataFrame(records)
    assert report.groupby(['arm','method']).regions.sum().eq(784).all()
    report.to_csv(out/'fusion_regions.csv',index=False)


def main():
    start = t0()
    from .diagnostics import summarize
    source = snapshot(new_id())
    cert = require('quality')
    assert read(STUDY/'scored/score.json')['protocol']==cert['protocol']
    out = STUDY/'tables'
    count = replay_ap()
    print('exact P2b pixel AP',count,flush=True)
    groups = {m:('Q' if not spec['k'] else f"K{spec['k']}") for m,spec in METHODS.items()}
    images = summary(STUDY,inputs()[0],groups,PAIRS,METHODS)
    p,head = contrasts(out,PRIMARY)
    print('focal fixed / gated',int(head.fixed_all.sum()),int(head.gated_all.sum()),len(head),flush=True)
    effects(images,out)
    fusion(pd.read_pickle(STUDY/'scored/regions.pkl'),images,out)
    summarize(plans('quality'),out,images)
    files = {p.name:sha(p) for p in sorted(out.glob('*.csv'))}
    write(out/'metrics.json',dict(files=files,execution=elapsed(start),cmd=sys.argv,
          protocol=cert['protocol'],input=sha(STUDY/'scored/score.json'),source=source,
          parent_pixel=PIXEL_PARENT,exact_ap=count))
    print('verified',len(files),elapsed(start),flush=True)


if __name__=='__main__':
    main()
