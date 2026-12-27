"""Small generated panel checking the two independent bootstrap paths and bidirectional counts."""
import numpy as np
import pandas as pd

from redistribution import analysis as a


def test_transition_counts_and_swaps():
    p = pd.DataFrame(dict(x1=[0, 1, 0], x2=[1, 0, 2], y1=0, y2=0, ties1=[1, 1, 2],
                          ties2=1, side=1, group=['A', 'B', 'A']))
    q = p.assign(x1=0, x2=1, ties1=1)
    counts, moved, ties = a.movement(p, q)
    assert counts == dict(same_order=1, swapped=1, different_windows=1, tied_images=1,
                          moved_tied=1, moved_unique=0, groups_moved=1)
    assert moved.tolist() == ties.tolist() == [False, False, True]
    assert a.transitions(np.array([1, 0, 0, 1, 1]), np.array([1, 0, 1, 0, 0])) == dict(
        gains=2, losses=1, retained=1, missed_both=1)


def test_strongest_is_within_arm_and_budget():
    records = []
    for arm in a.ARMS:
        for method in a.METHODS:
            # FLapEnergy is a targeted mechanism comparison. It cannot win this control set.
            coverage = 1. if method == 'FLapEnergy' else 0.5
            miss = float(method in ('Q01', 'K16RGB'))
            ms = 1. if method in ('Q04', 'Q06', 'K16Std') else 2.
            records.append(dict(arm=arm, method=method, db='equal-db', area=10, hot=1, coverage=coverage,
                miss=miss, ap=0.1, gated_coverage=0.2, false_open=0.3, gated_actual=0.05, p50_ms=ms, p95_ms=ms))
    frame = pd.DataFrame(records)
    pairs = pd.DataFrame([dict(arm=arm, method=m, control=c, delta=0., ci_low=None, ci_high=None, status='few',
        change_groups=0, a2=0., real=0., without_vial=0., fixed_support=False, gated_support=False)
        for m, c in a.PAIRS for arm in a.ARMS]).set_index(a.PAIR)
    result = a.strongest(frame, frame, pairs)
    assert set(result.loc[result.family.eq('Q'), 'control']) == {'Q04'}
    assert set(result.loc[result.family.eq('K16'), 'control']) == {'K16Std'}


def test_equal_db_and_group_resampling_for_component_ranks(monkeypatch, tmp_path):
    roster = []
    for i in range(388):
        g = i % 212
        cat = 'vial' if g == 211 else ('a', 'b', 'c', 'd', 'e', 'f')[g % 6]
        db = 'a2' if cat in ('a', 'b', 'c', 'vial') else 'real'
        roster.append(dict(uid=str(i), group=str(g), category=cat, db=db, kind='tiny', stratum='tiny',
                           regions=2 + (i < 8)))
    roster = pd.DataFrame(roster).set_index('uid').sort_index()
    ids = ['DPhaseLow', 'Q11']
    monkeypatch.setattr(a, 'PAIRS', [tuple(ids)])
    monkeypatch.setattr(a, 'METHODS', ids)
    monkeypatch.setattr(a, 'ARMS', ['M'])
    images, regions = [], []
    for u, row in roster.iterrows():
        for j, method in enumerate(ids):
            meta = dict(uid=u, arm='M', method=method)
            images.append(dict(**meta, group=row.group, x1=0, x2=1+j, y1=0, y2=0, ties1=1, ties2=1, side=1, opened=1-j))
            for k in range(row.regions):
                auc = float((j == 0) and row.db == 'a2' and row.category != 'vial')
                regions.append(dict(**meta, component=k+1, auc=auc, top01=0.01, ge50=(j+k)%2, win=auc, tie=0.))
    data = pd.DataFrame(regions)
    by_image = a.rank_summary(data, roster, tmp_path)
    counts, pairs = a.compare_arm(('M', pd.DataFrame(images), data, roster))
    assert counts[0]['gains'] + counts[0]['losses'] == 784
    assert pairs[0]['delta'] == .375 and pairs[0]['without_vial'] == .5
    assert pairs[1]['change_groups'] == 0 and np.isnan(pairs[1]['ci_low'])
    design = a.resample.design(roster, 'tiny')
    for pair in pairs:
        assert a.resample.compare(by_image, roster, pd.DataFrame([pair]), design) < 3e-12
