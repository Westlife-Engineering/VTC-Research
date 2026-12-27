"""Synthetic post-decision comparisons only, including mixed and absent support."""
import io
import json

import numpy as np
import pandas as pd
import pytest

from transfer import paired, replicate


def _fixture(stage='C'):
    methods = ['Q01', 'Q11', 'Q19', 'Q06', 'Harmonic', 'HarmonicShift', 'HarmonicWeight']
    candidates = []
    if stage != 'A0':
        methods += ['RingPhase', 'RingShift', 'BoxPhase', 'RingLap', 'LapEnergy', 'RingChroma']
        candidates = [dict(method='RingPhase', parent='Q11', stage='A2')]
    decision = dict(methods=methods, stage=stage, status='passed', candidates=candidates)
    labels, images = [], []
    # For Q11 vs Q01, Real has a singleton class (+1) and two classes
    # of five groups (+.5 and +.8). VisA has two classes (0 and +.6).
    pools = {'real': [[1], [1, 1, 1, 0, 0], [1, 1, 1, 1, 0]]}
    if stage == 'C':
        pools.update(visa=[[0], [1, 1, 1, 0, 0]], ksdd2=[[1]], ad=[[]])
    for db, classes in pools.items():
        for i, values in enumerate(classes):
            for j, val in enumerate(values + [None]):
                group = f'unpublished-{db}-{i}-{j}'
                repeat = db == 'real' and (i, j) == (1, 0)
                for k, score in enumerate([val, 0] if repeat else [val]):
                    uid = f'private-{len(labels)}'
                    tiny = score is not None
                    labels.append(dict(db=db, category=str(i), uid=uid, group=group, width=50,
                                       height=50, pixels=int(tiny), positive=tiny, tiny=tiny,
                                       stratum='tiny' if tiny else 'normal'))
                    for m in methods:
                        c = score if m in ('Q11', 'RingPhase') else int(j == 0 and m == 'Q06')
                        images.append(dict(uid=uid, arm='M', method=m,
                                           coverage=c if tiny else None, miss=1-c if tiny else None))
    sets = dict(labels=pd.DataFrame(labels), images=pd.DataFrame(images))
    return sets, decision


def _reference(sets, decision):
    methods = decision['methods']
    pairs = [(m, c) for m in ('Q11','Harmonic','RingPhase') if m in methods
             for c in methods if m != c]
    family = [('Q11','Q01'), ('Harmonic','Q19'), ('RingPhase','Q19'), ('RingPhase','Q11')]
    lab = sets['labels'].set_index('uid')
    parts = {d:[d] for d in lab.db.unique()}
    if decision['stage'] == 'C':
        parts['main'] = ['real','visa']
    out = []
    for metric in ('coverage', 'miss'):
        scores = sets['images'].pivot(index='uid', columns='method', values=metric)
        scores.loc[lab.index[~lab.tiny]] = np.nan
        for db, dbs in parts.items():
            table = lab.loc[lab.db.isin(dbs)]
            primary = db == 'main' and metric == 'coverage'
            results = paired.compare(table, scores.loc[table.index], pairs, 4 if primary else 0)
            for r in results:
                formal = primary and (r['method'], r['control']) in family
                if not formal:
                    r.update(bonferroni_m=0, simultaneous_high=None, simultaneous_low=None)
                out.append(dict(db=db, arm='M', metric=metric, formal=formal, **r))
    csv = pd.DataFrame(out).to_csv(index=False)
    return pd.read_csv(io.StringIO(csv), float_precision='round_trip')


def test_hierarchical_deletions_and_missing_support():
    sets, decision = _fixture()
    source = _reference(sets, decision)
    info, rows = replicate.verify(sets, decision, source)
    assert info['status'] == 'passed' and info['max_error'] <= 1e-12
    saved = json.dumps([info, rows], allow_nan=False)
    assert 'private-' not in saved and 'unpublished-' not in saved
    assert sum(r['formal'] for r in rows) == 4
    assert {r['control'] for r in rows if r['method'] == 'RingPhase'} >= {
        'RingShift','BoxPhase','RingLap','RingChroma','Q11','Q19','Q06'}
    focus = {r['db']:r for r in rows if (r['method'], r['control'], r['metric'])
             == ('Q11','Q01','coverage')}
    real, main = focus['real'], focus['main']
    assert real['paired_images'] == 12 and real['paired_groups'] == 11
    assert real['delta'] == pytest.approx(2.3 / 3)
    assert real['group_leaveouts'] == 11 and real['class_leaveouts'] == 3
    assert real['min_group_leaveout'] == pytest.approx(.65)
    assert real['max_group_leaveout'] == pytest.approx(2.5 / 3)
    assert main['min_group_leaveout'] == pytest.approx((.65 + .3) / 2)
    assert main['max_group_leaveout'] == pytest.approx((2.3 / 3 + .6) / 2)
    assert main['exclude_small_classes'] == pytest.approx((.65 + .6) / 2)
    assert main['retained_groups'] == 15 and main['retained_classes'] == 3
    assert main['simultaneous_low'] is not None and main['bootstrap_valid'] == 2000
    assert focus['ksdd2']['min_group_leaveout'] is None
    assert focus['ksdd2']['exclude_small_classes'] is None
    assert focus['ad']['delta'] is None and focus['ad']['bootstrap_valid'] == 0


def test_mixed_strata_preserve_invalid_draws():
    sets, decision = _fixture('A0')
    lab, images = sets['labels'], sets['images']
    # Only the first class can lose all tiny support in a draw. One of its
    # two 'other' groups contains both a tiny and a larger defect.
    idx = lab.index[lab.category == '0']
    lab.loc[idx, 'stratum'] = 'other'
    lab.loc[idx[1], ['pixels', 'positive']] = [50, True]
    duplicate = lab.loc[idx[1]].copy()
    duplicate['uid'] = 'other-image'
    duplicate['group'] = lab.loc[idx[0], 'group']
    lab.loc[len(lab)] = duplicate
    other = images.uid.eq(lab.loc[idx[1], 'uid'])
    images.loc[other, ['coverage', 'miss']] = [0, 1]
    sets['images'] = pd.concat([images, images.loc[other].assign(uid='other-image')])
    _, rows = replicate.verify(sets, decision, _reference(sets, decision))
    assert all(0 < r['bootstrap_valid'] < 2000 for r in rows)
    assert any(r['status'] == 'incomplete-bootstrap' for r in rows)
    assert all(r['ci_low'] is None for r in rows)


def test_missing_main_library_cannot_reweight_the_other_one():
    sets, decision = _fixture()
    lab = sets['labels']
    visa = lab.db.eq('visa')
    lab.loc[visa, ['pixels', 'positive', 'tiny', 'stratum']] = [0, False, False, 'normal']
    images = sets['images']
    images.loc[images.uid.isin(lab.loc[visa, 'uid']), ['coverage', 'miss']] = np.nan
    _, rows = replicate.verify(sets, decision, _reference(sets, decision))
    main = [r for r in rows if r['formal']]
    assert len(main) == 4
    assert all(r['dbs'] == 1 and r['expected_dbs'] == 2 and r['paired_groups'] == 11
               and r['delta'] is None and r['min_group_leaveout'] is None
               and r['exclude_small_classes'] is None and r['bootstrap_valid'] == 0
               and r['status'] == 'too-few-classes' for r in main)


def test_comparison_corruption_rejected():
    sets, decision = _fixture('A0')
    source = _reference(sets, decision)
    index = source.index[source.method.eq('Q11') & source.control.eq('Q01')][0]
    for col in ('paired_groups','change_groups','bootstrap_valid','ci_low','worst_omission','delta'):
        wrong = source.copy()
        wrong.loc[index, col] += .1
        with pytest.raises(ValueError, match=col):
            replicate.verify(sets, decision, wrong)
    with pytest.raises(ValueError, match='missing paired'):
        replicate.verify(sets, decision, source.drop(index))
    with pytest.raises(ValueError):
        replicate.verify(sets, decision, pd.concat([source, source]))
    sets['labels'].loc[0, 'stratum'] = 'other'
    with pytest.raises(ValueError, match='stratum'):
        replicate.verify(sets, decision, source)
