"""CPU selector tests. --dev checks only the signed KSDD2 development geometry."""

import hashlib
import json
import struct
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import site_routes as routes


def oracle(ap, signal, k, remove, add):
    """Build one arm independently using Python sorts and sets."""
    ranked = sorted(range(576), key=lambda i: (-float(ap[i]), i))
    rank = {i: j for j, i in enumerate(ranked)}
    baseline = set(ranked[:192])
    signal_ranked = sorted(ranked, key=lambda i: (-float(signal[i]), i))
    critical = [i for i in signal_ranked if i in baseline][:k]
    pairs = []
    if remove == 'critical':
        dropped = critical
    elif remove == 'tail':
        dropped = ranked[192-k:192]
    elif remove == 'random':
        key = hashlib.sha256(b'E006/P17/42\0' + struct.pack('<576f', *ap)).digest()
        dropped = [i for _, i in sorted((hashlib.sha256(key + struct.pack('<H', i)).hexdigest(), i)
                                         for i in baseline)[:k]]
    else:
        candidates = baseline.difference(critical)
        dropped = []
        for c in critical:
            err, distance, row = min((abs(float(ap[i]) - float(ap[c])), abs(rank[i] - rank[c]), i)
                                     for i in candidates)
            candidates.remove(row)
            dropped.append(row)
            pairs.append(dict(critical=c, placebo=row, ap_abs_error=err, ap_rank_distance=distance))
    source = ranked if add == 'ap' else signal_ranked
    added = [i for i in source if i not in baseline][:k]
    keep = baseline.difference(dropped).union(added)
    return [i for i in ranked if i in keep], dropped, added, pairs


class SiteRoutes(unittest.TestCase):
    def test_inventory_and_independent_oracle(self):
        spec = routes.inventory()
        self.assertEqual(json.loads(json.dumps(spec, allow_nan=False)), spec)
        self.assertEqual(len(set(routes.ARMS)), 56)
        self.assertEqual(tuple(a['arm'] for a in spec['arms']), routes.ARMS)
        rng = np.random.default_rng(19)
        ap = rng.integers(-20, 60, 576).astype(np.float32) / np.float32(16.)
        signal = rng.integers(-12, 30, 576).astype(np.float64)
        original = ap.copy(), signal.copy()
        orders, diagnostics = routes.choose(ap, signal)
        second_orders, second_diagnostics = routes.choose(ap, signal)
        self.assertEqual(tuple(orders), tuple(diagnostics))
        self.assertEqual(tuple(orders), routes.ARMS)
        self.assertEqual(diagnostics, second_diagnostics)
        self.assertEqual(json.loads(json.dumps(diagnostics, allow_nan=False)), diagnostics)
        signal_order = sorted(range(576), key=lambda i: (-signal[i], i))
        baseline = set(routes.ap192_order(ap).tolist())
        for arm in spec['arms']:
            name, k = arm['arm'], arm['k']
            with self.subTest(arm=name):
                expected, dropped, added, pairs = oracle(ap, signal, k, arm['remove'], arm['add'])
                order, report = orders[name], diagnostics[name]
                np.testing.assert_array_equal(order, expected)
                np.testing.assert_array_equal(order, second_orders[name])
                self.assertEqual(order.dtype, np.int16)
                self.assertEqual(len(order), 192)
                self.assertEqual((report['removed'], report['added']), (dropped, added))
                self.assertEqual(len(dropped), k)
                self.assertEqual(set(expected).difference(added).union(dropped), baseline)
                self.assertEqual(report['placebo_pairs'], pairs)
                self.assertEqual(report['placebo_ap_abs_error_sum'],
                                 sum(p['ap_abs_error'] for p in pairs) if pairs else None)
                self.assertEqual(report['ap_cost'], sum(float(ap[i]) for i in dropped)
                                 - sum(float(ap[i]) for i in added))
                self.assertEqual(report['ap_mass'], sum(float(ap[i]) for i in expected))
                self.assertEqual(report['retained_signal_top'], {
                    str(n): len(set(expected).intersection(signal_order[:n])) for n in routes.K
                })
                self.assertEqual(report['same_set_as'], [
                    other for other in routes.ARMS if other != name and np.array_equal(orders[other], order)
                ])
        np.testing.assert_array_equal(ap, original[0])
        np.testing.assert_array_equal(signal, original[1])

    def test_ties_and_exact_ap_score_priority(self):
        ap = np.ones(576, dtype=np.float32)
        signal = np.zeros(576, dtype=np.float64)
        signal[[99, 100]] = 1.
        np.testing.assert_array_equal(routes.ap192_order(ap), np.arange(192))
        orders, d = routes.choose(ap, signal)
        self.assertEqual(d['SITE_1_critical_ap']['removed'], [99])
        self.assertEqual(d['SITE_1_placebo_ap']['removed'], [98])
        self.assertEqual(d['SITE_1_placebo_ap']['placebo_pairs'], [
            dict(critical=99, placebo=98, ap_abs_error=0., ap_rank_distance=1)
        ])
        self.assertEqual(d['SITE_1_tail_ap']['removed'], [191])
        self.assertEqual(d['SITE_1_tail_ap']['added'], [192])
        self.assertEqual(d['SITE_1_tail_signal']['added'], [192])
        np.testing.assert_array_equal(orders['SITE_1_tail_ap'], [*range(191), 192])

        ap[:] = -1.
        ap[:192] = 4.
        ap[:3] = (2., 1., 1.e-8)
        signal[:] = 0.
        signal[1] = 1.
        self.assertEqual(np.abs(ap[0] - ap[1]), np.abs(ap[2] - ap[1]))
        _, d = routes.choose(ap, signal)
        self.assertEqual(d['SITE_1_placebo_ap']['removed'], [2])

    def test_extreme_and_invalid_inputs(self):
        amax = np.finfo(np.float32).max
        smax = np.finfo(np.float64).max
        ap = np.full(576, -amax, dtype=np.float32)
        ap[::2] = amax
        signal = np.full(576, smax, dtype=np.float64)
        signal[::3] = -smax
        with np.errstate(all='raise'):
            orders, d = routes.choose(ap, signal)
        self.assertEqual(len(orders), 56)
        self.assertTrue(all(v['ap_cost'] >= 0. for v in d.values()))
        self.assertEqual(d['SITE_96_tail_signal']['ap_cost'], 192. * float(amax))
        np.testing.assert_array_equal(routes.ap192_order(ap), np.arange(0, 384, 2))
        for a, s in ((ap.astype(np.float64), signal), (ap, np.zeros_like(signal, dtype=np.float32)),
                     (ap[:-1], signal), (ap, signal[:, None]), (list(ap), signal)):
            with self.subTest(ap_type=type(a), signal_shape=s.shape), self.assertRaises(ValueError):
                routes.choose(a, s)
        ap[0] = np.inf
        with self.assertRaises(ValueError):
            routes.ap192_order(ap)
        ap[0] = 0.
        signal[0] = np.nan
        with self.assertRaises(ValueError):
            routes.choose(ap, signal)

    def test_nested_scores_and_recomputed_placebo(self):
        ap = np.ones(576, dtype=np.float32)
        signal = np.arange(576, dtype=np.float64)
        signal[[10, 9, 8]] = [1000., 999., 998.]
        _, d = routes.choose(ap, signal)
        for small, large in zip(routes.K, routes.K[1:]):
            for add in routes.ADDITIONS:
                for remove in routes.REMOVALS:
                    lo, hi = d[f'SITE_{small}_{remove}_{add}'], d[f'SITE_{large}_{remove}_{add}']
                    self.assertEqual(lo['added'], hi['added'][:small])
                    if remove != 'placebo':
                        self.assertLess(set(lo['removed']), set(hi['removed']))
        self.assertEqual(d['SITE_1_placebo_ap']['removed'], [9])
        self.assertSetEqual(set(d['SITE_3_critical_ap']['removed']), {8, 9, 10})
        self.assertNotIn(9, d['SITE_3_placebo_ap']['removed'])

    def test_identity_when_different_interventions_swap_the_same_rows(self):
        ap = np.arange(576, dtype=np.float32)
        signal = ap.astype(np.float64)
        signal[-192:] *= -1
        orders, d = routes.choose(ap, signal)
        for k in routes.K:
            aliases = [f'SITE_{k}_{r}_{a}' for r in ('critical', 'tail') for a in routes.ADDITIONS]
            for name in aliases:
                self.assertEqual(d[name]['same_set_as'], [b for b in aliases if b != name])
                np.testing.assert_array_equal(orders[name], orders[aliases[0]])

    def test_partition_adapter_keeps_query_order_and_product_scope(self):
        maps = np.broadcast_to(np.array([
            [0., .5, .75, 1., 1.75], [2., 1.25, 1.5, 1.75, .25], [0., 1., .5, .75, .5]
        ], dtype=np.float32)[:, :, None], (3, 5, 576))
        ref_a = np.broadcast_to(np.array([[0., 0., .25, .5], [0., .5, 1.25, 1.5]],
                                        dtype=np.float32)[:, :, None], (2, 4, 576))
        ref_b = np.broadcast_to(np.array([[0., .5, .75, 1.], [0., 1., 1.75, 2.]],
                                        dtype=np.float32)[:, :, None], (2, 4, 576))
        refs = {cat: [{'group_id': f'normal{cat}{i}'} for i in (1, 2)] for cat in ('A', 'B')}
        query = [{'category': cat, 'group_id': f'q{i}'} for i, cat in enumerate(('B', 'A', 'B'))]
        open_column = Mock(return_value=maps)
        reference = Mock(side_effect=lambda ds, cat: {'A': ref_a, 'B': ref_b}[cat])
        cohort = Mock(return_value=(refs, query))

        def normalized(values, n, axes):
            self.assertEqual(values.dtype, np.float64)
            self.assertEqual(axes, (0, 2))
            self.assertEqual(n, 2)
            middle = np.median(values[:n], axis=axes, keepdims=True)
            mad = np.median(np.abs(values[:n] - middle), axis=axes, keepdims=True)
            return (values - middle) / np.maximum(1.e-8, mad)

        sources = dict(cache_maps=SimpleNamespace(open_column=open_column,
                       MAPS=('a0', 'a2_block8', 'a2_block16', 'a2_block24', 'ap192')),
                       common6=SimpleNamespace(cohort=cohort),
                       normal_support=SimpleNamespace(reference=reference),
                       risk=SimpleNamespace(normalized=normalized))
        with patch.dict(sys.modules, sources):
            ap, signal = routes.partition_inputs('VisA', 'cal')
            open_column.assert_called_once_with('VisA', 'cal', 'input')
            cohort.assert_called_once_with('VisA', 'cal')
            self.assertEqual([c.args for c in reference.call_args_list], [('VisA', 'A'), ('VisA', 'B')])
            np.testing.assert_array_equal(ap, maps[:, 4])
            expected = np.array([-1., 7. / 3., -2. / 3.], dtype=np.float64)
            np.testing.assert_allclose(signal, np.broadcast_to(expected[:, None], signal.shape),
                                       atol=1.e-15, rtol=0.)
            refs['B'][0]['group_id'] = query[0]['group_id']
            with self.assertRaisesRegex(ValueError, 'groups overlap'):
                routes.partition_inputs('VisA', 'cal')


def development_geometry():
    start = time.perf_counter()
    ap, signal = routes.partition_inputs('KSDD2', 'dev')
    from cache_maps import ORDERS, open_column
    from common6 import cohort, hashfile, keyset, load, run_dir
    from normal_support import reference
    from policy import FORMULA

    assert ap.shape == signal.shape == (631, 576)
    signed_orders = open_column('KSDD2', 'dev', 'order')[:, ORDERS.index('AP192')]
    raw = open_column('KSDD2', 'dev', 'input')
    normal = reference('KSDD2', 'surface').astype(np.float64)
    independently_normalized = []
    for layer in (1, 2, 3):
        ref = normal[:, layer, :].ravel()
        median = np.median(ref)
        mad = np.median(np.abs(ref - median))
        independently_normalized.append((raw[:, layer, :].astype(np.float64) - median) / max(1.e-8, mad))
    np.testing.assert_array_equal(signal, np.stack(independently_normalized, axis=1).mean(1))

    parent = run_dir('matched-utilities')
    receipt = load(parent / 'accepted.json')
    path = parent / 'dev.npy'
    assert receipt['keys'][path.name] == keyset(cohort('KSDD2', 'dev')[1])
    assert receipt['outputs'][path.name] == hashfile(path)
    assert receipt['design']['raw']['dev'] == hashfile(run_dir('dev') / 'accepted.json')
    assert receipt['design']['criteria'][53] == dict(utility='U53', anomaly='top', beta=0., weight=6)
    utility_source = Path(__file__).resolve().parents[1] / 'matched' / 'utilities.py'
    assert receipt['design']['files']['utilities.py'] == hashfile(utility_source)
    archived_u53 = np.load(path, mmap_mode='r', allow_pickle=False)[:, 53, FORMULA.index('AP192')]

    support = np.argsort(-signal, axis=1, kind='stable')[:, :routes.K[-1]]
    spec = routes.inventory()['arms']
    costs = {arm: 0. for arm in routes.ARMS}
    same_set_images = {arm: 0 for arm in routes.ARMS}
    baseline_u53 = []
    digest = hashlib.sha256()
    choose_seconds = 0.
    for i, (a, s, signed_order) in enumerate(zip(ap, signal, signed_orders)):
        baseline = routes.ap192_order(a)
        np.testing.assert_array_equal(baseline, signed_order)
        baseline_u53.append(np.isin(support[i, :6], baseline).mean())
        t = time.perf_counter()
        orders, diagnostics = routes.choose(a, s)
        choose_seconds += time.perf_counter() - t
        in_ap = set(baseline.tolist())
        assert tuple(orders) == tuple(diagnostics) == routes.ARMS
        for info in spec:
            arm, k = info['arm'], info['k']
            order, d = orders[arm], diagnostics[arm]
            assert len(order) == len(set(order)) == 192
            assert set(d['removed']) == in_ap.difference(order)
            assert set(d['added']) == set(order).difference(in_ap)
            assert len(d['removed']) == len(d['added']) == k
            assert d['ap_cost'] >= 0.
            assert d['retained_signal_top']['6'] == np.isin(support[i, :6], order).sum()
            assert all(np.array_equal(orders[arm], orders[x]) for x in d['same_set_as'])
            digest.update(order.astype('<i2', copy=False).tobytes())
            costs[arm] += d['ap_cost']
            same_set_images[arm] += bool(d['same_set_as'])
        for k in routes.K:
            for add in routes.ADDITIONS:
                assert diagnostics[f'SITE_{k}_critical_{add}']['added'] == (
                    diagnostics[f'SITE_{k}_placebo_{add}']['added']
                ) == diagnostics[f'SITE_{k}_tail_{add}']['added'] == (
                    diagnostics[f'SITE_{k}_random_{add}']['added'])
    np.testing.assert_array_equal(archived_u53, baseline_u53)
    print(f'dev geometry: {len(ap)} images, {len(routes.ARMS)} endpoints per image, '
          f'AP192 and U53 exact, order SHA-256 {digest.hexdigest()}')
    print(f'CPU wall: choose {choose_seconds:.3f} s ({1000 * choose_seconds / len(ap):.3f} ms/image), '
          f'full check {time.perf_counter() - start:.3f} s')
    print('mean AP cost range:', min(costs.values()) / len(ap), max(costs.values()) / len(ap),
          'images with any same-set peer per endpoint:', min(same_set_images.values()),
          max(same_set_images.values()))


if __name__ == '__main__':
    if sys.argv[1:] == ['--dev']:
        development_geometry()
    else:
        unittest.main()
