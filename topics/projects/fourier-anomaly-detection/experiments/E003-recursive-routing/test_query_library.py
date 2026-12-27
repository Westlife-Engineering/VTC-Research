"""Synthetic, CPU-only tests for G45. No registered support, map or prediction reads."""

import unittest

import numpy as np

import query_library as q


def oracle(d, order, omit):
    ids = [i for i in order if i != omit]
    means = {j: sum(map(float, d[j])) / len(d[j]) for j in ids}
    near = sorted(ids, key=means.get)
    far = sorted(ids, key=means.get, reverse=True)
    cover = [near[0]]
    while len(cover) < 8:
        def loss(i):
            return sum(map(float, d[cover + [i]].min(0)))
        cover.append(min((j for j in ids if j not in cover), key=loss))
    return {q.NEAR: near[:8], q.FAR: far[:8], q.ONE: near[:1],
            q.FIRST: ids[:1], q.COVER: cover, q.EIGHT: ids[:8]}


def source(action):
    row = dict.fromkeys(q.bi.SOURCE, 0)
    row.update(arm=action, action=action, steps=192, visual_hash="sim")
    return row


class QueryLibraryTest(unittest.TestCase):
    def test_priority_and_omission(self):
        gen = np.random.default_rng(450)
        for n in (12, 32):
            order = gen.permutation(n).tolist()
            for d in (np.ones((n, 576), np.float32),
                      gen.integers(0, 9, size=(n, 576)).astype(np.float32) / 8):
                for omit in (None, order[0], order[7], order[-1]):
                    current = d.copy()
                    if omit is not None:
                        current[omit] = np.nan
                    actual = q.choose(current, order, omit)
                    self.assertEqual({k: v.tolist() for k, v in actual.items()}, oracle(d, order, omit))
        with self.assertRaises(AssertionError):
            q.choose(d, [order[1], *order[1:]])
        with self.assertRaises(AssertionError):
            q.choose(d.astype(float), order)
        with self.assertRaises(AssertionError):
            q.choose(d, order, omit=n)

    def test_accumulation_and_complements(self):
        d = np.ones((12, 576), np.float32)
        order = list(range(12))
        d[:2] = .5
        d[0, 0] = np.nextafter(np.float32(.5), np.float32(1))
        self.assertEqual(d[0].mean(), d[1].mean())
        self.assertEqual(q.choose(d, order)[q.ONE].tolist(), [1])
        d[0] = .4
        d[1:8] = .41
        d[8, :288], d[8, 288:] = 0., .9
        d[9, :288], d[9, 288:] = .9, .01
        chosen = q.choose(d, order)
        self.assertEqual(chosen[q.NEAR].tolist(), order[:8])
        self.assertEqual(chosen[q.COVER][:3].tolist(), [0, 8, 9])
        self.assertLess(d[chosen[q.COVER]].min(0).sum(), d[chosen[q.NEAR]].min(0).sum())

    def test_support_replenishment(self):
        n = 12
        ii = np.arange(n)
        gen = np.random.default_rng(92)
        order = gen.permutation(n).tolist()
        pairs = gen.random((n, n, 576), dtype=np.float32)
        pairs[ii, ii] = 2
        taps = gen.random((3, n, n, 2304), dtype=np.float32)
        taps[:, ii, ii] = np.inf
        # When the first donor is the query, the replacement is the only exact match.
        first = order[0]
        taps[:, first, order[8]] = 0.
        normal = np.empty((n, 4, 576), dtype=np.float32)
        normal[:, 0] = pairs.min(1)
        normal[:, 1:] = taps.min(2).reshape(3, n, 576, 4).max(3).transpose(1, 0, 2)
        data, old, picks = q.support(normal, pairs, taps, order)
        self.assertEqual(picks[q.FIRST][first], order[1:2])
        self.assertEqual(picks[q.EIGHT][first], order[1:9])
        self.assertTrue(np.all(data[q.EIGHT][first, 1:] == 0))
        self.assertTrue(np.all(old[first, 1:] > 0))
        for j in range(n):
            for a in q.ARMS:
                keep = picks[a][j]
                self.assertNotIn(j, keep)
                self.assertEqual(len(set(keep)), q.CAP[a])
                expected = taps[:, j][:, keep].min(1).reshape(3, 576, 4).max(-1)
                np.testing.assert_array_equal(data[a][j, 1:], expected)
                np.testing.assert_array_equal(data[a][j, 0], normal[j, 0])
        taps[1, 3, 3, 0] = 0
        with self.assertRaises(AssertionError):
            q.support(normal, pairs, taps, order)

    def test_cross_corner_and_summary(self):
        n = 12
        order = list(reversed(range(n)))
        sim = np.zeros((n, q.maps.WIDTH), np.float32)
        for p in range(4):
            sim[order[p], 576 + p] = np.float32(1.0001)
        full, data, selected, merger, d = q.online(sim, order)
        self.assertEqual(full[1, 0], 0.)
        self.assertEqual(data[q.ONE][1, 0], 1.)
        self.assertEqual(data[q.EIGHT][1, 0], 0.)
        self.assertEqual(d[:, 0, 0].max(-1).min(), 1.)
        self.assertTrue(all(np.array_equal(x[0], full[0]) for x in data.values()))
        anchor = q.ref.estimate(np.zeros((n, 4, 576), np.float32))
        group = {a: source(a) for a in (q.bi.LOW, q.bi.HIGH)}
        outcomes = {a: q.ref.emit(a, x, anchor, group) for a, x in data.items()}
        stats = q.Summary()
        risk = q.ref.route(full, anchor)[2]["PKB0131"]
        for _ in range(2):
            stats.update(("sim", "p", "A", "tiny"), order, np.array([0, 1]), full, data,
                         selected, merger, d, outcomes, anchor, risk, outcomes[q.EIGHT])
        out = stats.records()
        self.assertEqual(len(out["cells"]), 48)
        self.assertEqual(len(out["usage"]), 6*n)
        gates = {v["arm"]: v for v in out["gates"]}
        self.assertEqual(gates[q.ONE]["same_peak_rate"], .5)
        self.assertEqual(gates[q.EIGHT]["both_peak_rate"], 1.)
        self.assertEqual(gates[q.EIGHT]["legacy_changed"], 0)
        self.assertEqual(gates[q.FIRST]["middle_bytes"], q.ref.BYTES_PER_IMAGE)
        self.assertEqual(gates[q.ONE]["middle_pool_bytes"], n*q.ref.BYTES_PER_IMAGE)
        self.assertEqual(gates[q.COVER]["middle_pairs"], 8*3*2304*2304)
        self.assertEqual(gates[q.EIGHT]["distinct"], 8)
        self.assertEqual(gates[q.EIGHT]["active"], 4)
        owners = [v for v in out["usage"] if v["arm"] == q.EIGHT]
        self.assertEqual(owners[0]["patches"], 2*(3*2304-3))
        self.assertEqual(owners[1]["patches"], 2)
        self.assertEqual(owners[5]["chosen"], 2)
        self.assertEqual(owners[5]["used"], 0)

    def test_g42_witness(self):
        n = 12
        order = list(range(n))
        gen = np.random.default_rng(84)
        sim = gen.uniform(-1., 1., (n, q.maps.WIDTH)).astype(np.float32)
        normal = gen.random((n, 4, 576), dtype=np.float32)
        full = q.maps.expand(sim)
        group = {a: source(a) for a in (q.bi.LOW, q.bi.HIGH)}
        base = {b: q.ref.estimate(normal[:, idx]) for b, idx in q.ref.bg.KEEP.items()}
        gates = {b: q.ref.emit(f"b6_{b}_bin", full[list(idx)], base[b], group)
                 for b, idx in q.ref.bg.KEEP.items()}
        old = q.ref.estimate(normal + .1)
        witness = q.ref.emit(q.WITNESS, q.maps.middle_only(sim, order[:8]), old, group)
        settings = {"sim/p": (base, dict.fromkeys(q.ARMS, base["p"]), order, old)}
        item = dict(dataset="sim", product="p", role="calibration")
        row = dict(key="sim/p", visual="sim", maps=q.gate.sha_array(full), support_index=None, n=n)
        args = item, group, gates, row, sim, settings
        outcomes = list(q.derive(*args, witness, q.Summary()))
        self.assertEqual([v["arm"] for v in outcomes], q.ARMS)
        self.assertEqual(outcomes[-1]["maps_sha"], witness["maps_sha"])
        with self.assertRaises(AssertionError):
            q.derive(*args, dict(witness, maps_sha="corrupt"), q.Summary())


if __name__ == "__main__":
    unittest.main()
