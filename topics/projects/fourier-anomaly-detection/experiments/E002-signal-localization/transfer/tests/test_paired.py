"""Synthetic regression against the original paired E002 group resampler."""
import json

import numpy as np
import pandas as pd
import pytest

from signalops import statistics as st
from transfer import paired


PAIRS = [('a', 'b'), ('c', 'a'), ('b', 'a')]


def panel():
    rows = []
    rng = np.random.default_rng(307)
    for db, count in [('real', 3), ('a2', 2)]:
        for cat in range(count):
            for k in range(15):
                group = f'{db}.{cat}.{k}'
                level = st.STRATA[k//5]
                for i in range(3 if k in (0, 7, 10) else 1):
                    use = level == 'tiny' or (level == 'other' and k % 2 == 0 and i == 0)
                    rows.append((f'{group}.{i}', db, f'p{cat}', group, level,
                                 *(rng.random(3) if use else [np.nan]*3)))
    df = pd.DataFrame(rows, columns=['uid', 'db', 'category', 'group', 'stratum', 'a', 'b', 'c'])
    df = df.set_index('uid').sample(frac=1, random_state=4)
    return df.iloc[:, :4], df.iloc[:, 4:]


@pytest.mark.parametrize('m', [0, 4])
def test_original_two_library_regression(m):
    labels, values = panel()
    result = paired.compare(labels, values, PAIRS, m=m)
    json.dumps(result, allow_nan=False)
    for actual, (a, b) in zip(result, PAIRS, strict=True):
        reference, _ = st.paired_metric(labels, values[a], values[b], values[a].notna(), m=m)
        assert (actual['method'], actual['control']) == (a, b)
        for key in ('candidate_mean', 'opponent_mean', 'delta', 'ci_low', 'ci_high',
                    'simultaneous_low', 'simultaneous_high'):
            if np.isnan(reference[key]):
                assert actual[key] is None
            else:
                assert actual[key] == pytest.approx(reference[key], abs=2.e-14, rel=0)
        for key in ('group_increased', 'group_decreased', 'change_groups', 'group_tied',
                    'paired_groups', 'paired_images', 'image_increased', 'image_decreased',
                    'image_tied', 'bootstrap_valid', 'bonferroni_m', 'status'):
            assert actual[key] == reference[key]
        assert actual['classes'] == 5 and actual['dbs'] == 2 and actual['status'] == 'eligible'
        # Full re-estimation after removing each eligible class.
        omissions = []
        for db, category in labels.groupby(['db', 'category']).groups:
            keep = ~((labels.db == db) & (labels.category == category))
            summary, _ = st.paired_metric(labels[keep], values.loc[keep, a], values.loc[keep, b],
                                          values.loc[keep, a].notna(), bootstrap=False)
            omissions.append((summary['delta'], f'{db}/{category}'))
        assert actual['worst_omission'] == pytest.approx(min(omissions)[0])
        assert actual['omitted_at_min'] == min(omissions)[1]


def test_bootstrap_class_same_stream_across_chunks_and_mixed_strata():
    # Missing normal stratum consumes no random draws. A mixed stratum
    # retains all 127 slots, forcing the original resampler to chunk.
    rng = np.random.default_rng(764)
    strata = np.repeat(st.STRATA, [4, 127, 8])
    x = rng.normal(size=(len(strata), 4))
    x[:4] = np.nan
    x[7::5] = np.nan
    actual = paired._draw_class(x, strata, np.random.default_rng(42))
    for j in range(x.shape[1]):
        expected = st.bootstrap_class(pd.DataFrame(dict(stratum=strata, delta=x[:, j])),
                                      np.random.default_rng(42))
        np.testing.assert_allclose(actual[:, j], expected, rtol=0, atol=2.e-14)


def test_single_library_empty_class_and_mixed_invalid_draws():
    labels, values = panel()
    labels = labels[labels.db == 'real']
    values = values.loc[labels.index].copy()
    values.loc[labels.category == 'p2'] = np.nan
    result = paired.compare(labels, values, PAIRS)
    assert result[0]['status'] == 'eligible'
    assert result[0]['classes'] == 2 and result[0]['dbs'] == 1
    assert result[0]['simultaneous_low'] is None
    assert result[0]['omitted_at_min'] in ('real/p0', 'real/p1')
    # Class p1 is now supported only by one group in a mixed stratum.
    values.loc[(labels.category == 'p1') & (labels.group != 'real.1.10')] = np.nan
    rng = np.random.default_rng(42)
    frame = labels.assign(delta=values.a-values.b).groupby(
        ['db', 'category', 'group', 'stratum']).delta.mean().reset_index()
    draws = [st.bootstrap_class(g, rng) for _, g in frame.groupby('category') if g.delta.notna().any()]
    valid = np.isfinite(np.mean(draws, axis=0)).sum()
    assert 0 < valid < 2000
    for row in paired.compare(labels, values, PAIRS, m=4):
        assert row['status'] == 'incomplete-bootstrap' and row['bootstrap_valid'] == valid
        assert row['delta'] is not None and row['worst_omission'] is not None
        assert row['ci_low'] is row['ci_high'] is row['simultaneous_low'] is row['simultaneous_high'] is None


def test_macro_weights_and_one_class_stress_only():
    labels, values = panel()
    keep = ((labels.db == 'a2') & (labels.category == 'p0')) | (labels.db == 'real')
    labels, values = labels[keep].copy(), values[keep].copy()
    values.iloc[:] = 0.
    values.loc[labels.group == 'a2.0.0', 'a'] = 1.
    values.loc[labels.group == 'real.1.0', 'a'] = 1.
    # The same local group numbers may occur inside distinct classes.
    labels['group'] = labels.group.str.rsplit('.', n=1).str[-1]
    row = paired.compare(labels, values, PAIRS)[0]
    assert row['delta'] == pytest.approx((1/15 + 1/45)/2)
    assert row['image_increased'] == 6 and row['group_increased'] == 2
    assert row['better_classes'] == 2 and row['worse_classes'] == 0
    assert row['worst_omission'] == pytest.approx(1/30)
    assert row['omitted_at_min'] == 'real/p1'
    assert row['status'] == 'too-few-classes'
    single = labels.db == 'a2'
    row = paired.compare(labels[single], values[single], PAIRS, m=4)[0]
    assert row['status'] == 'too-few-classes' and row['delta'] == pytest.approx(1/15)
    assert row['ci_low'] is row['simultaneous_high'] is row['worst_omission'] is row['omitted_at_min'] is None


def test_missing_entire_library_and_no_targets():
    labels, values = panel()
    values.loc[labels.db == 'a2'] = np.nan
    for expected in (1, 0):
        row = paired.compare(labels, values, PAIRS)[0]
        assert row['dbs'] == expected and row['expected_dbs'] == 2
        assert row['bootstrap_valid'] == 0 and row['status'] == 'too-few-classes'
        assert row['candidate_mean'] is row['delta'] is row['ci_high'] is row['worst_omission'] is None
        json.dumps(row, allow_nan=False)
        values.iloc[:] = np.nan


def test_group_changes_and_degenerate_interval():
    labels, values = panel()
    values.iloc[:] = 0.
    values['c'] = .25
    values.loc[labels.group == 'real.0.0', 'a'] = [1., -1., 0.]
    values.loc[labels.group == 'real.1.1', 'a'] = 1.e-13
    values.loc[labels.group == 'real.2.1', 'a'] = 1.
    sparse, constant = paired.compare(labels, values, [('a', 'b'), ('c', 'b')], 4)
    assert sparse['status'] == 'too-few-change-groups'
    assert sparse['change_groups'] == 1 and sparse['image_increased'] == 2
    assert constant['status'] == 'degenerate-bootstrap'
    assert constant['bootstrap_valid'] == 2000
    assert constant['omitted_at_min'] == 'a2/p0'
    assert sparse['ci_low'] is constant['simultaneous_low'] is None


def test_three_libraries_reordering_and_joint_support():
    labels, values = panel()
    third = labels[labels.db == 'real'].copy()
    other = values.loc[third.index].copy()
    other.loc[other.a.notna(), ['a', 'b']] = [1., 0.]
    third['db'] = 'visa'
    third.index = other.index = 'visa/' + third.index
    labels = pd.concat([labels, third])
    values = pd.concat([values, other])
    result = paired.compare(labels, values, PAIRS, m=4)[0]
    separate = []
    for _, label in labels.groupby('db'):
        separate.append(paired.compare(label, values.loc[label.index], PAIRS[:1])[0]['delta'])
    assert result['dbs'] == 3 and result['classes'] == 8
    assert result['delta'] == pytest.approx(np.mean(separate))
    # Reordering the inputs or selecting just one pair cannot change the RNG stream.
    solo = paired.compare(labels.iloc[::-1], values.iloc[::-1, ::-1], PAIRS[:1], m=4)[0]
    for key in result:
        if isinstance(result[key], float):
            assert solo[key] == pytest.approx(result[key], abs=2.e-14, rel=0)
        else:
            assert solo[key] == result[key]


def test_degenerate_quantiles_despite_nonconstant_draws():
    labels = pd.DataFrame(dict(db='one', category=['x']*6+['y']*6,
                               group=range(12), stratum='tiny'))
    values = pd.DataFrame(dict(a=[.5]*12, b=[0.]*12))
    values.loc[0, 'a'] += 3.5e-12
    row = paired.compare(labels, values, [('a', 'b')], 4)[0]
    assert row['status'] == 'degenerate-interval'
    assert row['ci_low'] is row['ci_high'] is row['simultaneous_low'] is row['simultaneous_high'] is None


def test_invalid_inputs():
    labels, values = panel()
    for bad in [values.iloc[::-1], values.assign(extra=np.nan), values.assign(a=np.inf),
                values.assign(b='invalid'), values.rename(columns={'c':'a'})]:
        with pytest.raises(ValueError):
            paired.compare(labels, bad, PAIRS)
    for bad in [labels.assign(category=None), labels.assign(stratum='invalid')]:
        with pytest.raises(ValueError):
            paired.compare(bad, values, PAIRS)
    odd = labels.copy()
    odd.loc['real.0.0.0', 'stratum'] = 'other'
    with pytest.raises(ValueError):
        paired.compare(odd, values, PAIRS)
    with pytest.raises(ValueError):
        paired.compare(labels, values, [('a', 'missing')])
    with pytest.raises(ValueError):
        paired.compare(labels, values, PAIRS, -1)
    with pytest.raises(ValueError):
        paired.compare(pd.concat([labels, labels]), pd.concat([values, values]), PAIRS)
