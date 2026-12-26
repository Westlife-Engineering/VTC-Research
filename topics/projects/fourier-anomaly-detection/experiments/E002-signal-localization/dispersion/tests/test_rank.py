"""Synthetic development panels only. Exercise the public rank API without file output."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dispersion.rank import rank_tables
from signalops.publish import FORBIDDEN


def _image(kind, group, score, coverage=np.nan, light='standard', db='a2', category='fabric'):
    return dict(uid=f'{db}/{category}/{kind}/{group}/{light}', db=db, category=category,
                light=light, group=f'{kind}-{group}', kind=kind, method='Q11', arm='L',
                ref='main', area=10, hot=1, score=score, coverage=coverage)


def _class(score, coverage, *, tiny=5, normal=5, **meta):
    return ([_image('normal', i, .5, **meta) for i in range(normal)]
            + [_image('tiny', i, score, coverage, **meta) for i in range(tiny)])


@pytest.fixture
def tables(monkeypatch):
    writer = pd.DataFrame.to_csv
    seen = {}

    def capture(frame, path, **options):
        assert not set(frame) & FORBIDDEN
        assert options['index'] is False
        seen[path.name] = writer(frame, None, **options).splitlines()[0]

    monkeypatch.setattr(pd.DataFrame, 'to_csv', capture)
    monkeypatch.setattr(Path, 'mkdir', lambda *args, **kwargs: None)

    def run(rows):
        seen.clear()
        frame = pd.DataFrame(rows)
        result = rank_tables(frame, Path('.'))
        assert set(result) == {'rank_classes', 'rank_macro', 'rank_lights'}
        assert seen == {key+'.csv': ','.join(value.columns) for key, value in result.items()}
        return result

    return run


def test_ties_unequal_views_and_partial_coverage(tables):
    rows = [_image('normal', i, x) for i, x in enumerate([0, 2, 2, 1, 1])]
    rows += [_image('normal', 0, 0, light='a'), _image('normal', 0, 2, light='b')]
    rows += [_image('tiny', 0, 0, .5), _image('tiny', 0, 1, .25, light='b')]
    rows += [_image('tiny', i, 1, .25) for i in range(1, 5)]
    rows += [_image('tiny', i, 2, 0, light='a') for i in range(5)]
    rows += [_image('other', 0, -100, 1)]
    row = tables(rows)['rank_classes'].iloc[0]
    # A normal drawn from group 0 scores 0, 0, 2. The other four score 2, 2, 1, 1.
    r = np.array([1/15, 1/3, 23/30, 1/3, 23/30])
    c = np.array([.5, .25, 0, .25, 0])
    w = np.array([1/15, 1/15, 1/15, 4/10, 4/10])
    assert (row.normal_images, row.normal_groups, row.tiny_images, row.tiny_groups) == (7, 5, 11, 5)
    assert (row.covered_images, row.uncovered_images, row.covered_groups, row.uncovered_groups) == (6, 5, 5, 5)
    assert row['rank'] == pytest.approx(w @ r)
    assert row.coverage == pytest.approx(w @ c)
    assert row.joint == pytest.approx(w @ (c*r))
    assert row.coverage_rank == pytest.approx((w @ (c*r)) / (w @ c))
    assert row.covered_rank == pytest.approx(np.average(r[c>0], weights=w[c>0]))
    assert row.uncovered_rank == pytest.approx(23/30)
    assert row.covered_fraction == pytest.approx(w @ (c>0))
    assert (row.rank_min, row.rank_max) == pytest.approx((1/15, 23/30))
    assert (row.group_rank_min, row.group_rank_max) == pytest.approx((r[:3].mean(), r[3:].mean()))


def test_equal_database_macro_preserves_vial_and_divides_after_averaging(tables):
    rows = (_class(1, .5, tiny=10) + _class(0, 1, category='vial', tiny=1)
            + _class(.5, .25, db='real', category='box', tiny=6))
    result = tables(rows)
    vial = result['rank_classes'].set_index('category').loc['vial']
    assert vial.status == 'low_support' and vial.tiny_groups == 1 and pd.isna(vial.joint)
    macro = result['rank_macro'].set_index(['scope', 'db'])
    full, sub = macro.loc[('full', 'equal-db')], macro.loc[('without_vial', 'equal-db')]
    assert (full.classes, full.weak_classes, full.tiny_groups) == (3, 1, 17)
    assert (sub.classes, sub.weak_classes, sub.tiny_groups) == (2, 0, 16)
    assert (full['rank'], full.coverage, full.joint, full.coverage_rank) == pytest.approx((.5, .5, .1875, .375))
    assert (sub['rank'], sub.coverage, sub.joint, sub.coverage_rank) == pytest.approx((.75, .375, .3125, 5/6))
    assert np.isnan(sub.uncovered_rank)
    assert result['rank_lights'].empty


def test_zero_coverage_and_missing_normal_are_not_imputed(tables):
    rows = _class(.5, 0) + _class(1, 1, category='rice', normal=0)
    result = tables(rows)
    a = result['rank_classes'].set_index('category')
    assert (a.loc['fabric', ['rank', 'coverage', 'joint', 'uncovered_rank']] == [.5, 0, 0, .5]).all()
    assert a.loc['fabric', ['coverage_rank', 'covered_rank', 'covered_rank_min']].isna().all()
    assert a.loc['rice', 'status'] == 'missing_support' and a.loc['rice', 'normal_groups'] == 0
    assert a.loc['rice', ['rank', 'joint', 'coverage_rank']].isna().all()
    assert result['rank_macro']['rank'].isna().all()


def test_low_event_support_keeps_counts_but_hides_event_ranks(tables):
    rows = _class(.5, 0, tiny=6)
    rows[-1]['coverage'] = .5
    row = tables(rows)['rank_classes'].iloc[0]
    assert (row.covered_groups, row.uncovered_groups, row.uncovered_rank) == (1, 5, .5)
    assert row[['covered_rank', 'covered_rank_min', 'covered_rank_max']].isna().all()
    assert row.coverage == pytest.approx(1/12)


def test_light_pairs_match_both_group_panels_and_do_not_pool_normal_scores(tables):
    rows = _class(1, .5) + _class(1, 1, light='dark')
    for row in rows:
        if row['kind'] == 'normal' and row['light'] == 'dark':
            row['score'] = 2
    rows += [_image('normal', 9, 3), _image('tiny', 8, 0, 0), _image('normal', 8, 0, light='dark')]
    rows += _class(1, 1, light='shift', normal=4) + _class(1, 0, light='bright', normal=0)
    light = tables(rows)['rank_lights'].set_index(['light', 'paired_light'])
    assert len(light) == 6
    std, alt = light.loc[('standard', 'dark')], light.loc[('dark', 'standard')]
    assert (std.normal_groups, std.tiny_groups, alt.normal_groups, alt.tiny_groups) == (5, 5, 5, 5)
    assert (std['rank'], alt['rank'], alt.rank_delta, alt.coverage_delta) == (1, 0, -1, .5)
    assert (alt.rank_delta_min, alt.rank_delta_max, alt.coverage_rank_delta) == (-1, -1, -1)
    assert pd.isna(std.rank_delta)
    for key, n, status in [('shift', 4, 'low_support'), ('bright', 0, 'missing_support')]:
        for pair in [('standard', key), (key, 'standard')]:
            r = light.loc[pair]
            assert r.status == status and r.normal_groups == n and r.tiny_groups == 5
            assert r[['rank', 'coverage', 'joint', 'rank_delta', 'coverage_rank']].isna().all()


def test_crossed_panels_preserve_isolation_and_reject_identity_errors(tables):
    df = pd.concat([pd.DataFrame(_class(value, 1)).assign(arm=arm, method=method)
                    for arm in 'LM' for method, value in [('a', 0), ('b', 1)]], ignore_index=True)
    expected = tables(df)
    shuffled = tables(df.sample(frac=1, random_state=19))
    for key in expected:
        pd.testing.assert_frame_equal(expected[key], shuffled[key])
    assert list(expected['rank_classes']['rank']) == [0, 1, 0, 1]
    for bad in [df.iloc[1:], pd.concat([df, df.iloc[:1]]), df.assign(area=9),
                df.assign(hot=0), df.assign(ref='other'), df.assign(score=np.inf),
                df.assign(coverage=np.nan), df.assign(coverage=1.1)]:
        with pytest.raises(ValueError):
            tables(bad)
    df.loc[0, 'group'] = 'other-group'
    with pytest.raises(ValueError, match='identities'):
        tables(df)
