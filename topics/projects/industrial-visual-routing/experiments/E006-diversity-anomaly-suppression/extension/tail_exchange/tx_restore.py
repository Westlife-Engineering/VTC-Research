"""P28d KSDD2 AP after restoring up to three lowered normal W scores to G."""

from argparse import ArgumentParser
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain, combinations
from math import comb, lcm
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'tail_reassignment'))
import ta_breakdown as signed
from analysis6 import checked_csv
from common6 import digest, hashfile, require
from ta_interval import DEST as INTERVAL, TRAITS, cd, p, write_json

DATASET = 'KSDD2'
DEST = INTERVAL.parent.parent / 'tail_exchange' / 'restore'
TABLES = HERE / 'results' / 'restore'
READINGS = ('raw', 'merged_1_8')
AP_COLUMNS = [TRAITS.index(k) for k in ('ap', 'rounded_ap')]
ARITIES = (1, 2, 3)


@dataclass(frozen=True)
class Restoration:
    combinations: int
    above_g: int
    equal_g: int
    below_g: int
    minimum: int | None
    positions: tuple[int, ...]


@dataclass(frozen=True)
class Profile:
    weights: np.ndarray
    baseline: np.ndarray
    effects: np.ndarray
    g_num: int

    def key(self):
        # Candidate rows retain cohort order. The key preserves their positions,
        # even when several rows have identical effects on positive thresholds.
        return (self.g_num, self.weights.tobytes(), self.baseline.tobytes(), self.effects.tobytes())


def weights_for(n):
    scale = lcm(*range(1, n + 1))
    return scale, [0, *(scale // j for j in range(1, n + 1))]


def exact_number(weights, denominators, scale):
    return sum(int(w) * scale[d] for w, d in zip(weights, denominators, strict=True))


def profile(w, g, positive, scale):
    candidates = np.flatnonzero(~positive & (w < g))
    # At each distinct positive score, include every negative tied at that score.
    thresholds, counts = np.unique(w[positive], return_counts=True)
    thresholds, counts = thresholds[::-1], counts[::-1]
    true_positives = counts.cumsum()
    weights = counts * true_positives
    neg = np.sort(w[~positive])
    baseline = true_positives + len(neg) - np.searchsorted(neg, thresholds, side='left')
    effects = (w[candidates, None] < thresholds) & (g[candidates, None] >= thresholds)
    g_num = cd.ev.num(g, positive, scale)
    return candidates, Profile(weights, baseline, effects, g_num)


def enumerate_profile(rank, scale, denominator, n_positive):
    # AP estimates use positive terms with no cancellation. The tolerance covers
    # rounding in the terms, their sum, the normalization and both operands.
    guard = 32 * n_positive * np.finfo(np.float64).eps
    g_ap = rank.g_num / denominator
    exact_cache = {}

    def number(base):
        key = base.tobytes()
        if key not in exact_cache:
            exact_cache[key] = exact_number(rank.weights, base, scale)
        return exact_cache[key]

    results = []
    n = len(rank.effects)
    for k in ARITIES:
        total = comb(n, k)
        if not total:
            results.append(Restoration(0, 0, 0, 0, None, ()))
            continue
        groups = np.fromiter(chain.from_iterable(combinations(range(n), k)), dtype=np.intp,
                             count=total * k).reshape(total, k)
        denominators = rank.baseline + rank.effects[groups].sum(axis=1, dtype=np.int32)
        scores = (rank.weights / denominators).sum(axis=1) / n_positive
        # combinations is lexicographic. The first exact minimizer wins a tie.
        contenders = np.flatnonzero(scores <= scores.min() + guard)
        winner = min(contenders, key=lambda j: number(denominators[j]))
        lowest = number(denominators[winner])
        above = int(np.count_nonzero(scores > g_ap + guard))
        below = int(np.count_nonzero(scores < g_ap - guard))
        equal = 0
        for j in np.flatnonzero(np.abs(scores - g_ap) <= guard):
            value = number(denominators[j])
            above += value > rank.g_num
            below += value < rank.g_num
            equal += value == rank.g_num
        require(above + equal + below == total, 'combination count partition')
        results.append(Restoration(total, above, equal, below, lowest,
                                   tuple(int(i) for i in groups[winner])))
    return tuple(results)


def read_scores(scope):
    source = scope.receipt['libraries'][DATASET]
    root = INTERVAL / DATASET
    with signed.signed_npz(root / 'cohort.npz', source['files']['cohort.npz']) as panel:
        labels, ids = panel['labels'], panel['test_ids']
        require(panel['products'].size == 1 and np.all(panel['test_product'] == 0),
                'KSDD2 interval contains exactly one product')
    require(labels.shape == ids.shape == (1004,) and np.bincount(labels).tolist() == [894, 8, 102]
            and len(set(ids)) == len(ids) and all(ids), 'signed KSDD2 cohort and unique image IDs')
    size = scope.receipt['rows_per_archive']
    starts = range(0, len(scope.rows), size)
    require(set(source['files']) == {'cohort.npz', *(f'{i:04d}.npz' for i in starts)},
            'signed KSDD2 archive coverage')
    parts = []
    for start in starts:
        subset = scope.indices[(scope.indices >= start) & (scope.indices < start + size)] - start
        if not len(subset):
            continue
        name = f'{start:04d}.npz'
        with signed.signed_npz(root / name, source['files'][name]) as shard:
            require(np.array_equal(shard['states'], [r['id'] for r in scope.rows[start:start + size]]),
                    'signed KSDD2 state order ' + name)
            g, w = (shard[k][subset] for k in ('test_G', 'test_W'))
            library = shard['library'][subset]
            require(g.shape == w.shape == (len(subset), len(ids)) and library.shape[1] == 16,
                    'signed KSDD2 image and scenario axes ' + name)
            parts.append((g, w, library[:, [0, 15]][:, :, AP_COLUMNS]))
    g, w, ap = (np.concatenate(parts_by_field) for parts_by_field in zip(*parts, strict=True))
    a, b = scope.duplicate
    require(len(g) == len(scope.ids) and np.isfinite(g).all() and np.isfinite(w).all()
            and np.array_equal(g[a], g[b]) and np.array_equal(w[a], w[b])
            and np.array_equal(ap[a], ap[b]), 'signed KSDD2 inputs and duplicate witness')
    return g, w, ap, labels > 0, ids


def analyze(scope, inputs):
    g_scores, w_scores, ap, positive, ids = inputs
    n_positive = int(positive.sum())
    lcm_scale, scale = weights_for(len(ids))
    denominator = lcm_scale * n_positive
    image_lookup = {image: index for index, image in enumerate(ids)}
    caches = {reading: {} for reading in READINGS}
    work = {reading: [0] * len(ARITIES) for reading in READINGS}
    rows = []
    for i, state in enumerate(scope.ids):
        label = scope.rows[scope.indices[i]]
        for j, reading in enumerate(READINGS):
            g, w = (g_scores[i], w_scores[i]) if j == 0 else (p.merge(g_scores[i]), p.merge(w_scores[i]))
            candidate, rank = profile(w, g, positive, scale)
            w_num = exact_number(rank.weights, rank.baseline, scale)
            require(w_num == cd.ev.num(w, positive, scale) and
                    np.allclose([rank.g_num / denominator, w_num / denominator], ap[i, :, j],
                                atol=1e-12, rtol=0), 'KSDD2 AP endpoints ' + state + ' ' + reading)
            key = rank.key()
            cache = caches[reading]
            if key not in cache:
                cache[key] = enumerate_profile(rank, scale, denominator, n_positive)
                for a, result in enumerate(cache[key]):
                    work[reading][a] += result.combinations
            for k, result in zip(ARITIES, cache[key], strict=True):
                idx = candidate[list(result.positions)]
                images = ids[idx]
                worst = delta = exact_ap = exact_delta = ''
                if result.minimum is not None:
                    require(len(idx) == k and np.all(np.diff(idx) > 0) and not positive[idx].any()
                            and np.all(w[idx] < g[idx]) and [image_lookup[v] for v in images] == idx.tolist(),
                            'restored normal image eligibility and signed ID ' + state + ' ' + reading)
                    restored = w.copy()
                    restored[idx] = g[idx]
                    require(cd.ev.num(restored, positive, scale) == result.minimum <= w_num,
                            'direct ranked AP of worst group ' + state + ' ' + reading)
                    worst = result.minimum / denominator
                    delta = (result.minimum - rank.g_num) / denominator
                    exact_ap = str(Fraction(result.minimum, denominator))
                    exact_delta = str(Fraction(result.minimum - rank.g_num, denominator))
                rows.append(dict(
                    state=state, case=label['case'], group=label['group'], reading=reading, restored=k,
                    eligible=len(candidate), combinations=result.combinations, strictly_above_G=result.above_g,
                    equal_G=result.equal_g, below_G=result.below_g, G_ap=rank.g_num / denominator,
                    W_ap=w_num / denominator, min_ap=worst, min_delta_ap=delta, min_ap_exact=exact_ap,
                    min_delta_ap_exact=exact_delta, worst_indices=' '.join(map(str, idx)),
                    worst_image_ids=' '.join(images),
                ))
    return rows, {mode: len(cache) for mode, cache in caches.items()}, work


def run(scope, root, tables, verify, smoke):
    rows, unique, work = analyze(scope, read_scores(scope))
    table = checked_csv(tables / 'restore.csv', rows, verify)
    aggregate = {
        reading: [sum(row['combinations'] for row in rows if row['reading'] == reading and row['restored'] == k
                      and row['group'] == 'better') for k in ARITIES]
        for reading in READINGS
    }
    files = ('tx_restore.py', 'test_tx_restore.py', '../tail_reassignment/ta_breakdown.py',
             '../tail_reassignment/ta_interval.py', '../gate_precision/precision.py', '../gate_limits/limit_screen.py')
    manifest = dict(
        interval_receipt=hashfile(INTERVAL / 'accepted.json'), interval_signature=signed.SIGNED_INTERVAL,
        cohort=scope.receipt['libraries'][DATASET]['files']['cohort.npz'], dataset=DATASET, smoke=smoke,
        scripts={name: hashfile(HERE / name) for name in files}, table={'restore.csv': table},
        distinct_states=len(scope.groups[signed.ALL]), witness=str(scope.ids[scope.duplicate[1]]),
        witness_duplicates=str(scope.ids[scope.duplicate[0]]), readings=list(READINGS), arities=list(ARITIES),
        unique_profiles=unique, enumerated_combinations=work, distinct_state_combinations=aggregate,
        image_index='zero based signed KSDD2 test cohort order',
        ap='all anomaly positives, exact score equality, precision after complete tie block',
        tie_break='lexicographically first cohort index tuple among exact minima',
        crossing='strict positive AP delta versus same-reading all G',
        missing='zero combinations and blank minimum and worst group when fewer than k eligible images',
    )
    fingerprint = write_json(root / 'accepted.json', dict(**manifest, sha256=digest(manifest)), verify, smoke)
    print('P28d KSDD2 restore', len(scope.ids), 'state labels', unique, work, fingerprint, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--verify', action='store_true', help='recompute and compare the output table and receipt')
    modes.add_argument('--smoke', action='store_true', help='write and verify a signed subset in /tmp')
    args = parser.parse_args()
    scope = signed.read_scope(args.smoke)
    if args.smoke:
        with TemporaryDirectory(prefix='e006-tx-restore-', dir='/tmp') as temporary:
            root = Path(temporary)
            run(scope, root / 'receipt', root / 'tables', False, True)
            run(scope, root / 'receipt', root / 'tables', True, True)
    else:
        run(scope, DEST, TABLES, args.verify, False)


if __name__ == '__main__':
    main()
