"""Independently reconcile each exported base measure with its underlying class rows."""
from __future__ import annotations

import argparse
import gzip
import math
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd

from .provenance import ROOT, HERE, checked, read


def validate_stage(base, receipt):
    name = receipt['stage']
    results = base/name
    scored = ROOT/'stages'/name/'scored'
    overall = pd.read_csv(results/'base.csv')
    classes = pd.read_csv(results/'by-class.csv')
    compare = ['coverage', 'miss', 'ap', 'false_open', 'iauroc', 'first', 'gated_coverage',
               'gated_actual', 'tiny_open', 'weighted', 'region_miss', 'region_touch', 'actual',
               'saved_windows', 'abnormal_coverage']
    assert not classes.duplicated(['arm', 'method', 'db', 'category']).any()
    groups = classes.groupby(['arm', 'method', 'db'])
    by_db = groups[compare].mean()
    assert by_db.groupby(level=[0, 1]).size().eq(2).all()
    means = by_db.groupby(level=[0, 1]).mean().sort_index()
    ref = overall.set_index(['arm', 'method']).sort_index()
    assert ref.index.equals(means.index)
    np.testing.assert_allclose(means.values, ref[compare].values, rtol=0, atol=1.1e-12)
    counts = ['images_available', 'tiny_images_scored', 'tiny_groups_scored', 'tiny_regions_scored',
              'tiny_regions_covered_50_draws', 'tiny_complete_miss_draws', 'tiny_open_images',
              'normal_images_calibrated', 'false_open_images', 'empty_images', 'windows_saved']
    actual = classes.groupby(['arm', 'method'])[counts].sum()
    np.testing.assert_array_equal(actual.values, ref[counts].values)
    times = pd.read_csv(scored/'timing.csv').groupby(['arm', 'method']).ms.quantile([.5, .95]).unstack()
    np.testing.assert_allclose(times.loc[ref.index], ref[['p50_ms', 'p95_ms']], rtol=0, atol=1e-9)
    main = pd.read_csv(results/'comparisons.csv')
    assert len(main) == 8 and not main.duplicated(['arm', 'family']).any()
    for pair in main.itertuples():
        a = ref.loc[(pair.arm, pair.candidate)]
        b = ref.loc[(pair.arm, pair.opponent)]
        for k, attr in [('coverage', 'coverage_delta'), ('miss', 'miss_delta'),
                        ('false_open', 'gate_false_open_delta'), ('gated_coverage', 'gate_coverage_delta'),
                        ('gated_actual', 'gate_actual_area_delta'), ('tiny_open', 'gate_tiny_open_delta'),
                        ('saved_windows', 'gate_saved_windows_delta')]:
            assert math.isclose(a[k]-b[k], getattr(pair, attr), abs_tol=1.1e-12, rel_tol=0), (pair, k)
        if name == 'P3':
            assert pair.fixed_roster_complete and pair.bonferroni_m == 8
            assert pair.coverage_change_groups >= 5 and pair.coverage_bootstrap_valid == 2000
            fixed = pair.coverage_simultaneous_low > 0 and a.miss <= b.miss
            assert fixed == (pair.confirmation == 'confirmed')
            gate = (fixed and a.false_open-b.false_open <= .02 and a.gated_actual <= b.gated_actual
                    and a.gated_coverage > b.gated_coverage)
            assert gate == (pair.gate_result == 'recommended')
    if receipt['cross_status'] == 'passed':
        joint = read(checked(Path(receipt['cross_uri']), receipt['cross']))
        assert not joint['e002_issues'] and not joint['e001_issues']
        audit = pd.read_csv(results/'E001/audit.csv.gz')
        assert audit.planned.sum() == joint['image_pairs']
        assert audit.jointly_successful.sum() == joint['joint_success']
        assert audit[['jointly_successful','signal_only','model_only','both_failed']].sum(axis=1).eq(audit.planned).all()
        assert audit.signal_only.sum() == joint['model_status_counts'].get('readout_not_scheduled', 0)
        cross = pd.read_csv(results/'E001/tiny-counts.csv')
        region = ['regions_signal_only', 'regions_model_only', 'regions_both', 'regions_neither']
        assert not cross.duplicated(['arm', 'method']).any()
        known = cross.localized_images.gt(0)
        assert cross.loc[known, region].sum(axis=1).eq(cross.loc[known, 'regions']).all()
        assert cross.loc[~known, region].isna().all().all()
        if name == 'P2b':
            def matching(path):
                df = pd.read_csv(path/'E001/complementarity.csv.gz')
                subset = df[df.comparison.eq('fixed_model_M') & df.kind.eq('tiny') & df.localized_images.gt(0)]
                return subset.set_index(['category', 'arm', 'method'], verify_integrity=True)
            before, after = matching(base/'P2a'), matching(results)
            assert joint['parent']['replay_trace']['acceptance_sha256'] == joint['parent']['versions']['replay_receipt']['acceptance_sha256']
            pd.testing.assert_frame_equal(before, after.loc[before.index], check_dtype=False, check_exact=True)
            print('P2a/P2b matched spatial summaries on', len(before), 'overlapping class/arm/method keys')
    print(name, len(overall), 'base configurations,', len(classes), 'class rows,', len(main), 'comparisons verified')


def check(base):
    ev = read(base/'evidence.json')
    assert ev['run'] == ROOT.name
    checked(HERE/'PLAN.md', ev['plan'])
    checked(ROOT/'meta/inputs.json', ev['inputs'])
    for name, fp in ev['published_sha256'].items():
        path = checked(base/name, fp)
        if name.endswith('.gz'):
            header = gzip.decompress(path.read_bytes()).splitlines()[0].decode().split(',')
            assert not {'uid', 'group', 'score', 'source_id', 'mask', 'path'}.intersection(header)
        if name.endswith('.svg'):
            ElementTree.parse(path)
    for receipt in ev['stages']:
        validate_stage(base, receipt)
    for path, fp in ev.get('startup_receipts', {}).items():
        checked(Path(path), fp)
    if 'backend_check' in ev:
        info = ev['backend_check']
        receipt = read(checked(Path(info['receipt']), info['sha256']))
        checked(HERE/'signalops/verify_rgb.py', receipt['code'])
        counts = pd.read_csv(base/'backend-check.csv')
        assert len(counts) == 4 and set(counts.arm) == {'M'}
        for row in counts.itertuples():
            ref = receipt['stages'][row.stage]
            assert row.queries == ref['n'] and row.same_both == ref[row.method]['same_both']
            assert row.same_both <= row.same_first <= row.queries
    if 'startup.csv' in ev['published_sha256']:
        start = pd.read_csv(base/'startup.csv')
        assert not start.duplicated(['session', 'gpu']).any()
        assert start.gpu.between(1, 7).all() and start.backend_ms.gt(0).all()
        cold = start[start.run_type.eq('standalone')]
        assert len(cold) == len(ev['startup_receipts'])
        assert (cold.process_synced_ms >= cold.backend_synced_ms).all()
        assert (cold.backend_synced_ms >= cold.backend_ms).all()
        for session, entries in start.groupby('session'):
            assert set(entries.gpu) == set(range(1, 8))
            assert read(ROOT/'logs'/session/'finish.json')['status'] == 'passed'
    print('verified', len(ev['published_sha256']), 'file hashes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base', nargs='?', type=Path, default=HERE/'results')
    check(parser.parse_args().base)
