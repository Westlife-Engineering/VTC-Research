"""Synthetic D116 checks against explicit repetition and lexicographic keys."""
import itertools
import unittest

import numpy as np

import quantile_route as qr


def expanded(cx, cy, gate, w, x, y, which, reverse, extreme):
    # Deliberately independent of the batched prefix sums and the single-image
    # evaluator. Materialize copies only in this small reference calculation.
    pool = [(a, b) for a, b, k in zip(cx, cy, w, strict=True) for _ in range(int(k))]
    top = max(a for a, _ in pool)

    def view(a, b):
        if extreme and a > top:
            return (2, a), 2
        side = "L" if a < gate else "H"
        local = [(p, q) for p, q in pool if (p < gate) == (a < gate)]
        if which not in (side, "both") or not local:
            return (1, b), 1
        r = sum(int(p >= a if reverse else p <= a) for p, _ in local)
        return (1, sorted(q for _, q in local)[max(0, r-1)]), 0

    cut = sorted(view(*pair)[0] for pair in pool)[-1-len(pool)//20]
    query = [view(a, b) for a, b in zip(x, y, strict=True)]
    cal = [view(a, b) for a, b in zip(cx, cy, strict=True)]
    return dict(score=[k[1] for k, _ in query], stage=[s for _, s in query],
                alarm=[k > cut for k, _ in query], cut=cut[1], top=top, gate=gate,
                cal_score=[k[1] for k, _ in cal], cal_replaced=[s == 0 for _, s in cal])


def modes():
    return itertools.product(("L", "H", "both"), (False, True), (False, True))


class QuantileRoute(unittest.TestCase):
    def test_expansion_across_blocks(self):
        cx = np.array([-2., -2., 0., 0., 1., 2., 4.])
        cy = np.array([41., 7., -2., 13., 7., -1., 0.])
        x = np.array([-4., -2., -1., 0., 0.5, 1., 3., 4., 5.])
        y = np.array([-1., 2., 3., 4., 0., 0., 5., 7., -4.])
        gates = np.resize(np.array([-3., 0., 0.5, 1., 6., 2.]), 259)
        w = np.random.default_rng(42).integers(0, 8, (len(gates), len(cx)), dtype=np.int32)
        w[:, 1] += 1
        w[::4] = [0, 0, 0, 0, 0, 0, 1]
        w[1::4] = [20, 0, 0, 0, 0, 0, 0]
        for a in (cx, cy, gates, w, x, y):
            a.setflags(write=False)
        for which, rev, end in modes():
            with self.subTest(which=which, reverse=rev, extreme=end):
                actual = qr.fit_apply(cx, cy, gates, w, x, y, which, reverse=rev, extreme=end)
                expected = [expanded(cx, cy, g, z, x, y, which, rev, end)
                            for g, z in zip(gates, w, strict=True)]
                self.assertEqual(set(actual), set(expected[0]))
                for key, value in actual.items():
                    self.assertEqual(value.dtype.kind, {"stage": "i", "alarm": "b",
                                                       "cal_replaced": "b"}.get(key, "f"))
                    np.testing.assert_array_equal(value, [r[key] for r in expected], err_msg=key)

    def test_ties_gate_and_lazy_batch(self):
        reads = []

        class Guard(np.ndarray):
            def __getitem__(self, index):
                cols = np.asarray(index).ravel().tolist()
                if any(j != 3 for j in cols):
                    raise AssertionError("unnecessary late read")
                reads.extend(cols)
                return super().__getitem__(index)

        y = np.array([np.nan, np.nan, np.nan, 30., np.nan]).view(Guard)
        # x==gate belongs to H. x==top never directly alarms, even at a tie.
        z = qr.fit_apply([0, 0, 1, 2], [30, 10, 20, 40], 1., [[2, 1, 3, 0]],
                         [-1., 0., .5, 1., 2.], y, "L", extreme=True)
        self.assertEqual(reads, [3])
        np.testing.assert_array_equal(z["stage"], [[0, 0, 0, 1, 2]])
        np.testing.assert_array_equal(z["score"], [[10, 30, 30, 30, 2]])
        np.testing.assert_array_equal(z["alarm"], [[False, False, False, False, True]])
        np.testing.assert_array_equal(z["cal_replaced"], [[True, True, False, False]])
        np.testing.assert_array_equal(z["cal_score"], [[30, 30, 20, 2]])
        self.assertEqual((z["cut"][0], z["top"][0]), (30., 1.))
        # Changing all hidden values must be immaterial, including extreme scores.
        alt = qr.fit_apply([0, 0, 1, 2], [30, 10, 20, 40], 1., [[2, 1, 3, 0]],
                           [-1., 0., .5, 1., 2.], [-1e30, 1e30, -2., 30., 9e9], "L", extreme=True)
        for key in z:
            np.testing.assert_array_equal(z[key], alt[key])

    def test_weighted_95_and_no_interpolation(self):
        z = qr.fit_apply([0, 1], [10, 20], 2., [[19, 1], [18, 1], [38, 2]],
                         [.5, .75], [10, 11], "H")
        np.testing.assert_array_equal(z["cut"], [10, 20, 10])
        np.testing.assert_array_equal(z["alarm"], [[False, True], [False, False], [False, True]])
        # Increasing x makes no change to the gate in the reverse control.
        z = qr.fit_apply([0, 1, 2], [10, 30, 20], 2., [[1, 1, 1]],
                         [-1., 0., .5, 1., 2.], [99]*5, "L", reverse=True)
        np.testing.assert_array_equal(z["score"], [[30., 30., 10., 10., 99.]])

    def test_large_multiplicities(self):
        # Side-specific cumulative counts exceed signed and unsigned 64-bit limits.
        n = 2**63
        w = np.array([[n, n], [n, 0], [0, n]], dtype=np.uint64)
        z = qr.fit_apply([0, 1], [30, 10], 2., w, [-1., 0., 1., 3.], [99]*4, "both")
        np.testing.assert_array_equal(z["cut"], [30., 30., 10.])
        np.testing.assert_array_equal(z["score"], [[10, 10, 30, 99],
                                                   [30, 30, 30, 99], [10, 10, 10, 99]])

    def test_single_callback_and_empty_side(self):
        cx = np.repeat([-2., 0., 1., 4.], [1, 6, 13, 1])
        cy = np.arange(len(cx), dtype=float)[::-1]
        x = np.array([-4., -2., 0., .5, 1., 4., 5.])
        y = np.array([10., -4., 20., 17., 19., 18., 23.])
        for which, rev, end in modes():
            for gate in (-3., 0., 1., 5.):
                z = qr.fit_apply(cx, cy, gate, np.ones((1, len(cx)), np.int16),
                                 x, y, which, reverse=rev, extreme=end)
                for j, a in enumerate(x):
                    calls = []

                    def read():
                        calls.append(j)
                        return y[j]

                    result = qr.single(cx, cy, gate, a, read, which, reverse=rev, extreme=end)
                    self.assertEqual(result, (z["alarm"][0, j], z["stage"][0, j],
                                              z["score"][0, j], z["cut"][0], z["top"][0]))
                    self.assertEqual(calls, [j] if z["stage"][0, j] == 1 else [])
        self.assertEqual(qr.single([0.], [2.], 1., 1., lambda: 3., "H"), (True, 1, 3., 2., 0.))
        self.assertEqual(qr.single([0.], [2.], 1., 1., lambda: self.fail(), "H", extreme=True),
                         (True, 2, 1., 2., 0.))

    def test_reject_invalid(self):
        args = dict(cal_x=[0., 1.], cal_y=[1., 2.], gate=1., w=[[1, 1]],
                    x=[1.], y=[2.], which="L")
        for key, value in [("cal_x", []), ("cal_y", [1.]), ("cal_y", [1., np.inf]),
                           ("gate", np.nan), ("gate", [1., 1.]), ("gate", [[1.]]),
                           ("w", [[0, 0]]), ("w", [[-1, 2]]), ("w", [[1., 2.]]),
                           ("w", [[1]]), ("w", [[1, 1], [0, 0]]), ("x", [np.nan]),
                           ("y", [np.nan]), ("y", []), ("which", "none"), ("reverse", 1)]:
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                qr.fit_apply(**{**args, key: value})
        with self.assertRaises(ValueError):
            qr.single([0.], [2.], 1., 1., lambda: np.nan, "L")


if __name__ == "__main__":
    unittest.main()
