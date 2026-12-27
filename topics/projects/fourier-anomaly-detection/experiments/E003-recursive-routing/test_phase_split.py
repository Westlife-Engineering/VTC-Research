"""Synthetic checks for G51. No registered files, cached examples or devices."""

import unittest

import numpy as np

import phase_split as g


def sample(n):
    rng = np.random.default_rng(51 + n)
    taps = rng.random((3, n, n, 2304), dtype=np.float32)
    idx = np.arange(n)
    taps[:, idx, idx] = np.inf
    normal = rng.random((n, 4, 576), dtype=np.float32)
    normal[:, 1:] = taps.min(2).reshape(3, n, 576, 4).max(3).transpose(1, 0, 2)
    return normal, taps, rng.permutation(n).tolist()


def actions():
    result = {}
    for a in (g.bi.LOW, g.bi.HIGH):
        r = dict.fromkeys(g.bi.SOURCE, 0)
        r.update(arm=a, action=a, id="q", steps=192, visual_hash="v", readout_arm=a)
        result[a] = r
    return result


class PhaseSplitTest(unittest.TestCase):
    def test_order_omit_and_wrap(self):
        for n in (12, 32):
            k = n // 4
            order = list(reversed(range(n)))
            for omit in [None, *order]:
                selected = g.plans(order, omit)
                self.assertEqual(list(selected), g.ARMS)
                for j in range(4):
                    for t in range(3):
                        slot = (j + t) % 4
                        rows = [order[(i+k) % n] if order[i] == omit else order[i]
                                for i in range(slot*k, (slot+1)*k)]
                        self.assertNotIn(omit, rows)
                        self.assertEqual(len(set(rows)), k)
                        self.assertEqual(selected[g.C[slot]][t].tolist(), rows)
                        self.assertEqual(selected[g.D[j]][t].tolist(), rows)
                counts = sorted(np.unique(selected[a]).size for a in g.D)
                self.assertEqual(counts, [3*k]*4 if omit is None else [3*k-1]*2 + [3*k]*2)
            self.assertEqual(order, list(reversed(range(n))))
        for bad in ([0]*12, list(range(13)), list(np.arange(12, dtype=float))):
            with self.assertRaises(AssertionError):
                g.plans(bad)
        with self.assertRaises(AssertionError):
            g.plans(list(range(12)), -1)

    def test_per_corner_and_covariance(self):
        selected = g.plans(list(range(12)))
        d = np.zeros((12, 3, 576, 4), dtype=np.float32)
        # The first block lacks a match for just cell 0 in every layer.
        d[:3, :, 0, :] = 1.
        # Different donors explain different query corners in cell 1.
        d[0, :, 1, :2] = 1.
        d[1:3, :, 1, 2:] = 1.
        full = np.zeros((4, 576), dtype=np.float32)
        full[0, 0] = 1.
        full[0, 1] = .5
        data = g.fields(full, d, selected)
        self.assertEqual(data[g.C[0]][1, 1], 0.)
        self.assertEqual(data[g.C[0]][1:, 0].tolist(), [1, 1, 1])
        self.assertEqual(data[g.D[0]][1:, 0].tolist(), [1, 0, 0])
        anchor = dict(layers=(np.zeros((1, 4, 1)), np.ones((1, 4, 1))))
        stats, cells = g.geometry(full, data, anchor)
        self.assertEqual(stats["max_rise"][0], .75)
        self.assertEqual(stats["second_rise"][0], 0.)
        self.assertEqual(stats["same_peaks"][0], 1)
        for name in ("grid", "peaks"):
            x = cells[name]
            self.assertEqual(x["cross"][:4].sum(), 3.)
            self.assertEqual(x["cross"][4:].sum(), 0.)
            self.assertEqual(x["total_sq"][:4].sum(), 9.)
            self.assertEqual(x["total_sq"][4:].sum(), 3.)
            self.assertEqual(x["max_error"][0], .75)
        data[g.D[1]][1, 14] = .2
        with self.assertRaises(AssertionError):
            g.geometry(full, data, anchor)

    def test_support_by_direct_index(self):
        normal, taps, order = sample(12)
        data, choices = g.support(normal, taps, order)
        for i, plan in enumerate(choices):
            for a in g.ARMS:
                self.assertNotIn(i, plan[a].ravel())
                np.testing.assert_array_equal(normal[i, 0], data[a][i, 0])
                for t, chosen in enumerate(plan[a]):
                    x = taps[t, i, chosen].reshape(3, 576, 4)
                    np.testing.assert_array_equal(x.min(0).max(-1), data[a][i, t+1])
        taps[0, 1, 1] = 0.
        with self.assertRaises(AssertionError):
            g.support(normal, taps, order)

    def test_witnesses_dispatch_and_buckets(self):
        normal, taps, order = sample(32)
        data, choices = g.support(normal, taps, order)
        anchors = {b: g.ref.estimate(normal[:, idx]) for b, idx in g.ref.bg.KEEP.items()}
        fitted = {a: g.ref.estimate(data[a]) for a in g.ARMS}
        prior = {a: g.ref.estimate(data[a]) for a in (g.q.EIGHT, g.q.WITNESS)}
        settings = {"mock/p": (anchors, order, fitted, prior, g.plans(order))}
        summary = g.Summary()
        for j, x in enumerate(normal):
            summary.observe(("mock", "p", "support", "support"), x, {a: v[j] for a, v in data.items()},
                            choices[j], anchors["p"], fitted, prior)
        sim = np.random.default_rng(51).uniform(-1, 1, (32, g.maps.WIDTH)).astype(np.float32)
        full = g.maps.expand(sim)
        first = g.maps.middle_only(sim, order[:8])
        group = actions()
        gates = {b: g.ref.emit(f"b6_{b}_bin", full[list(idx)], anchors[b], group)
                 for b, idx in g.ref.bg.KEEP.items()}
        witnesses = {a: g.ref.emit(a, first, f, group) for a, f in prior.items()}
        for role in ("A", "calibration"):
            item = dict(dataset="mock", product="p", id="q", label=0, role=role, sha256="s")
            row = dict(key="mock/p", visual="v", image="s", role=role, support_index=None,
                       maps=g.gate.sha_array(full), n=32)
            args = item, group, gates, row, sim, settings, witnesses, witnesses
            results = g.derive(*args, summary)
            self.assertEqual([r["arm"] for r in results], g.ARMS)
            for r in results:
                self.assertEqual(r["action"], g.bi.HIGH if r["branch"] == "H" else g.bi.LOW)
                self.assertEqual(r["readout_arm"], r["action"])
            self.assertEqual(results[0]["maps_sha"], g.gate.sha_array(first))
        gates_table, cells = summary.records({"mock/p": 32})
        self.assertEqual(len(gates_table), 24)
        self.assertEqual(len(cells), 48)
        for r in gates_table:
            if r["kind"] == "D":
                self.assertEqual(r["mean_union"], 23.5 if r["role"] == "support" else 24.)
        witnesses[g.q.EIGHT]["score"] = 99
        with self.assertRaises(AssertionError):
            g.derive(*args, summary)


if __name__ == "__main__":
    unittest.main()
