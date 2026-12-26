"""Read-only replication of selections, tiny mask scoring and the eight primary tests.

No production selector, component labeller, ranker or bootstrap helper is used.
The only outputs are separate dated receipts in the execution directory.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import math
from pathlib import Path
import sys
import zlib

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .provenance import ROOT, read, sha, checked, write, new_id, t0, elapsed
from .pixels import sealed_predictions
from .prepare import identities, data


@lru_cache(maxsize=80)
def axes(w, h, budget):
    s = math.floor(math.sqrt(budget * w * h / 200))
    s = min(s, w, h, max(w, h) // 2)
    def starts(n):
        return np.unique(np.r_[np.arange(0, n-s+1, max(1, s//8)), n-s])
    x, y = np.meshgrid(starts(w), starts(h))
    x, y = x.ravel(), y.ravel()
    possible = np.maximum.reduce((x, w-s-x, y, h-s-y)) >= s
    return x, y, s, possible


def replay_packet(path):
    req, rows = sealed_predictions(path)
    w, h = req['native']
    queries = rows[len(req['support']):]
    n = ties = total = 0
    with (path/'grid.z').open('rb') as buf:
        for query in queries:
            uid = query['uid']
            for entry in query['methods'].values():
                offset, length = entry['integrals']
                buf.seek(offset)
                flat = np.frombuffer(zlib.decompress(buf.read(length)), dtype='<i4')
                variants = entry['windows']
                fractions = list(dict.fromkeys(v[1] for v in variants))
                pos = len(fractions)*4
                header = dict(zip(fractions, flat[:pos].reshape(-1, 4)))
                for a, k, *actual in variants:
                    x, y, s, eligible = axes(w, h, a)
                    hi, same, _, err = map(int, header[k])
                    quota = w*h*k - 1000*hi
                    assert 0 < quota <= 1000*same and not err
                    end = pos + x.size*2
                    counts = flat[pos:end].reshape(-1, 2).astype(np.int64)
                    pos = end
                    assert np.all(counts >= 0) and (counts.sum(axis=1) <= s*s).all()
                    value = counts[:, 0]*(same*1000) + counts[:, 1]*quota
                    def best(mask):
                        mx = value[mask].max()
                        loc = np.flatnonzero(mask & (value == mx))
                        def tiebreak(index):
                            key = f"42/{uid}/{x[index]}/{y[index]}/{s}/{s}"
                            return sha256(key.encode('utf-8')).digest()
                        idx = min(loc, key=tiebreak) if len(loc) > 1 else loc[0]
                        return idx, int(mx)/(1000*same*s*s), len(loc)
                    u, v1, n1 = best(eligible)
                    allowed = np.maximum(abs(x-x[u]), abs(y-y[u])) >= s
                    v, v2, n2 = best(allowed)
                    expected = [x[u], y[u], x[v], y[v], s, v1, v2, n1, n2]
                    assert actual == expected, (path, a, k, actual, expected)
                    n += 1
                    total += len(x)
                    ties += int(max(n1, n2) > 1)
                assert pos == len(flat)
    return Counter(packets=1, window_pairs=n, tied_pairs=ties, grid_candidates=total)


def sparse_components(mask):
    """Build an undirected graph on foreground pixels using four forward offsets."""
    y, x = np.nonzero(mask)
    stride = mask.shape[1]+2
    key = y*stride + x
    assert len(key)
    edges = []
    for offset in (1, stride-1, stride, stride+1):
        ix = np.searchsorted(key, key+offset)
        src = np.flatnonzero((ix < key.size) & (key[ix.clip(max=key.size-1)] == key+offset))
        edges.append(np.stack((src, ix[src])))
    u, v = np.concatenate(edges, axis=1)
    graph = coo_matrix((np.ones(u.size, np.int8), (u, v)), shape=(len(x), len(x)))
    n, labels = connected_components(graph, directed=False)
    return [(x[labels==i], y[labels==i]) for i in range(n)]


@lru_cache(maxsize=1)
def source_ids():
    assert (ROOT/'meta/anonymous.key').exists()
    return identities()


def mask_check(pair):
    uid, table = pair
    source = source_ids()[uid]
    mask = data.load_mask(source)
    assert 0 < mask.sum()*400 < mask.size
    regions = sparse_components(mask)
    n = len(regions)
    assert table.regions.eq(n).all() and table.pixels.eq(mask.sum()).all()
    side = table.side.to_numpy().astype(np.int64)[:, None]
    def inside(x, y, k):
        dx = x[None, :]-table['x'+k].to_numpy().astype(np.int64)[:, None]
        dy = y[None, :]-table['y'+k].to_numpy().astype(np.int64)[:, None]
        return ((dx >= 0) & (dx < side) & (dy >= 0) & (dy < side)).sum(axis=1)
    both, first, den = [], [], []
    for x, y in regions:
        left = inside(x, y, '1')
        first.append(left)
        both.append(left+inside(x, y, '2'))
        den.append(len(x))
    numerator = np.array(both)
    pixels = np.array(den)[:, None]
    np.testing.assert_array_equal(table.coverage, (numerator*2 >= pixels).mean(axis=0))
    np.testing.assert_array_equal(table['first'], (np.array(first)*2 >= pixels).mean(axis=0))
    np.testing.assert_array_equal(table.miss, ~numerator.any(axis=0))
    np.testing.assert_array_equal(table.region_miss, (numerator==0).mean(axis=0))
    np.testing.assert_array_equal(table.weighted, numerator.sum(axis=0)/pixels.sum())
    return Counter(tiny_masks=1, tiny_components=n, tiny_mask_checks=len(table),
                   tiny_component_checks=n*len(table))


def resample(table, metric):
    # The input group stratum is reconstructed separately for every class.
    draws = np.random.default_rng(42)
    within = defaultdict(list)
    classes = {}
    changes = 0
    for (db, category), sub in table.groupby(['db', 'category'], sort=True):
        means = []
        by_stratum = defaultdict(list)
        for _, images in sub.groupby('group', sort=True):
            level = max(('normal','tiny','other').index(kind) for kind in images.kind)
            assert images.stratum.eq(('normal','tiny','other')[level]).all()
            delta = images[metric].dropna()
            value = math.fsum(delta)/len(delta) if len(delta) else np.nan
            by_stratum[level].append(value)
            if np.isfinite(value):
                means.append(value)
                changes += int(abs(value)>1e-12)
        if not means:
            continue
        classes[db, category] = math.fsum(means)/len(means)
        selected = []
        for _, values in sorted(by_stratum.items()):
            if np.isfinite(values).any():
                selected.append(draws.choice(np.array(values), (2000,len(values)), replace=True))
        within[db].append(np.nanmean(np.column_stack(selected), axis=1))
    assert set(within)=={'a2','real'}
    dist = sum(sum(group)/len(group) for group in within.values()) / 2
    dist = np.sort(dist[np.isfinite(dist)])
    def estimate(skip=None):
        return math.fsum(np.mean([v for k,v in classes.items() if k!=skip and k[0]==lib])
                         for lib in ('a2','real'))/2
    def percentile(p):
        i = (len(dist)-1)*p
        lo, hi = math.floor(i), math.ceil(i)
        return dist[lo]+(dist[hi]-dist[lo])*(i-lo)
    return estimate, changes, len(dist), percentile


def paired_audit(directory, images):
    stage = directory.name
    primary = images[(images.ref=='main') & (images.area==10) & (images.hot==1)]
    table = pd.read_csv(directory/'tables/main_comparisons.csv')
    weak = pd.read_csv(directory/'tables/weak_class_sensitivity.csv')
    out = Counter()
    assert len(table)==8
    for row in table.itertuples(index=False):
        def panel(method):
            df = primary[(primary.method==method)&(primary.arm==row.arm)].set_index('uid',verify_integrity=True)
            assert np.array_equal(df.opened, df.score > df.threshold)
            return df.sort_index()
        candidate, baseline = panel(row.candidate), panel(row.opponent)
        assert candidate.index.equals(baseline.index)
        pairs = candidate[['db','category','group','kind','stratum']].copy()
        assert pairs.equals(baseline[pairs.columns])
        tiny, normal = pairs.kind.eq('tiny'), pairs.kind.eq('normal')
        pairs['coverage'] = (candidate.coverage-baseline.coverage).where(tiny)
        pairs['miss'] = (candidate.miss-baseline.miss).where(tiny)
        pairs['gate_coverage'] = (candidate.coverage*candidate.opened - baseline.coverage*baseline.opened).where(tiny)
        pairs['gate_actual_area'] = candidate.opened*candidate.actual - baseline.opened*baseline.actual
        pairs['gate_false_open'] = (candidate.opened-baseline.opened).where(normal)
        pairs['gate_tiny_open'] = (candidate.opened-baseline.opened).where(tiny)
        pairs['gate_saved_windows'] = 2*(baseline.opened-candidate.opened)
        def same(a,b):
            assert abs(a-b)<1e-12,(stage,row.arm,row.family,a,b)
        for metric in pairs.columns[5:]:
            point, changes, valid, q = resample(pairs, metric)
            same(point(),getattr(row,metric+'_delta'))
            out['paired_estimands'] += 1
            if metric != 'coverage':
                continue
            assert changes==row.coverage_change_groups and valid==row.coverage_bootstrap_valid
            if stage=='P2a':
                assert pd.isna(row.coverage_ci_low)
                continue
            if changes>=5 and q(.975)-q(.025)>1e-12:
                same(q(.025),row.coverage_ci_low)
                same(q(.975),row.coverage_ci_high)
                out['pointwise_intervals'] += 1
                if stage=='P3':
                    assert row.bonferroni_m==8
                    same(q(.025/8),row.coverage_simultaneous_low)
                    same(q(1-.025/8),row.coverage_simultaneous_high)
                    accepted = q(.025/8)>1e-12 and row.miss_delta<=1e-12
                    assert accepted==(row.confirmation=='confirmed')
                    out['simultaneous_intervals'] += 1
            elif stage=='P3':
                assert row.confirmation!='confirmed'
            for key, count in pairs[tiny].groupby(['db','category']).group.nunique().items():
                if count<5:
                    s = weak[(weak.relation=='main') & (weak.metric=='coverage') &
                             (weak.arm==row.arm) & (weak.method==row.candidate) &
                             (weak.db==key[0]) & (weak.category==key[1])]
                    assert len(s)==1
                    same(point(key),s.without_class_delta.iloc[0])
                    out['sensitivity_checks'] += 1
    return out


def run(stage, workers):
    clock = t0()
    path = ROOT/'stages'/stage
    acceptance = read(path/'accepted.json')
    assert acceptance['stage']==stage and acceptance['status']=='passed'
    for key, fp in acceptance['metrics']['tables'].items():
        checked(path/'tables'/key, fp)
    score = read(checked(path/'scored/score.json',acceptance['metrics']['score']))
    images = pd.read_pickle(checked(path/'scored/images.pkl',score['files']['images.pkl']))
    tiny = images[images.kind.eq('tiny')&images.method.ne('random')]
    quality = read(checked(path/'quality-verified.json',acceptance['quality']))
    packets = []
    for task, fingerprint in quality['tasks'].items():
        task_dir = ROOT/'tasks'/task
        task_record = read(checked(task_dir/'accepted.json',fingerprint))
        packets.append(task_dir/task_record['attempt'])
    results = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for checks in pool.map(replay_packet,packets):
            results.update(checks)
        assert results['window_pairs']==quality['counts']['window_pairs']
        print('replayed',dict(results),flush=True)
        for checks in pool.map(mask_check,tiny.groupby('uid',sort=False),chunksize=3):
            results.update(checks)
    assert results['tiny_masks']==acceptance['metrics']['tiny_images']
    assert results['tiny_components']==acceptance['metrics']['tiny_regions']
    results.update(paired_audit(path,images))
    receipt = dict(stage=stage, status='passed', checks=dict(results), source=sha(Path(__file__)),
                   acceptance=sha(path/'accepted.json'), command=sys.argv, time=elapsed(clock))
    output = ROOT/'audits'/stage/(new_id()+'.json')
    write(output,receipt)
    print('audit',stage,output.name,receipt['time'],dict(results))


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=('P2a','P2b','P3'))
    ap.add_argument('--workers',type=int,default=6)
    opts = ap.parse_args()
    run(opts.stage,opts.workers)
