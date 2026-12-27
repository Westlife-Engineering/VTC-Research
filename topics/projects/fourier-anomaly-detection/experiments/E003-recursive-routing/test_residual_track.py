"""R46 CPU synthetic trajectories. No registered images, banks or predictions."""
import json
import unittest
from unittest.mock import patch

import numpy as np

import residual_track as rt


N, K = 576, 192
F = np.float32


def gram(rng):
    x = rng.standard_normal((N, 24)).astype(F)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x @ x.T


def forbidden():
    raise AssertionError("requested unused field")


def distances(g):
    d = F(1) - g
    np.fill_diagonal(d, np.inf)
    return d


def farthest(g):
    """Independent farthest-first rule. First maximize nearest OTHER-row distance."""
    d = distances(g)
    order = [int(d.min(axis=0).argmax())]
    while len(order) < K:
        nearest = d[order].min(axis=0)
        nearest[order] = -np.inf
        order.append(int(nearest.argmax()))
    return np.asarray(order)


def oracle(g, a, r, *, mapped, weight, penalty):
    """Recompute the candidate distances and score with directed columns and stable ties."""
    d, rd = distances(g), distances(r)
    pending = np.ones(N, bool)
    cover = np.zeros(N, F)
    order = []
    for _ in range(K):
        keep = np.flatnonzero(pending)
        base = (d[order] if order else d).min(axis=0)[keep]
        if mapped:
            alt = (rd[order] if order else rd).min(axis=0)[keep]
            if not np.all(alt == alt[0]):
                rank = np.argsort(alt, kind="stable")
                base[rank] = np.sort(base)
        score = base + F(weight)*np.maximum(F(0), a[keep] - F(penalty)*cover[keep])
        chosen = int(keep[score.argmax()])
        order.append(chosen)
        pending[chosen] = False
        y, x = divmod(chosen, 24)
        for row in range(max(y-1, 0), min(y+2, 24)):
            for col in range(max(x-1, 0), min(x+2, 24)):
                j = row*24 + col
                if pending[j]:
                    cover[j] = max(cover[j], F(max(0., g[chosen, j])) * a[chosen])
    return np.asarray(order)


class Tracks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(46)
        cls.g, cls.r = gram(rng), gram(rng)
        cls.a = rng.random(N, dtype=F)
        for x in (cls.g, cls.r, cls.a):
            x.setflags(write=False)

    def test_numeric_and_identity(self):
        cases = {
            rt.CHECK: (self.g, True, 2., .1),
            "r46_no_cover": (self.g, True, 2., 0.),
            "r46_no_both": (self.g, False, 2., 0.),
            "r46_rank_only": (self.g, True, 0., 0.),
            "r46_raw_fixed": (self.r, False, 2., .1),
            "r46_raw_off": (self.r, False, 2., 0.),
        }
        for arm, (basis, mapped, weight, penalty) in cases.items():
            with self.subTest(arm=arm):
                actual, info = rt.select(arm, self.g, self.a, self.r)
                expected = oracle(basis, self.a, self.r, mapped=mapped, weight=weight, penalty=penalty)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(info["weight"], weight)
                self.assertEqual(info["residual_distance"], mapped)
                self.assertEqual(info["schedule"], "fixed" if penalty else "off")
                self.assertFalse(info["residual_cover"])
                self.assertEqual(info["action"], rt.LOW)
                self.assertEqual(info["steps"], 192)
                json.dumps(info, allow_nan=False)
        mother, _ = rt.native.select(rt.LOW, rt.FULL_GRID, K, self.g, self.a, self.r)
        np.testing.assert_array_equal(rt.select(rt.CHECK, self.g, self.a, self.r)[0], mother)

    def test_farthest_first_and_lazy_suppliers(self):
        raw, meta = rt.select("r46_raw_only", forbidden, forbidden, self.r)
        np.testing.assert_array_equal(raw, farthest(self.r))
        self.assertEqual(meta["residual_sha"], rt.row_signature(self.r))
        plain, meta = rt.select("r46_plain_only", self.g, forbidden, forbidden)
        np.testing.assert_array_equal(plain, farthest(self.g))
        self.assertIsNone(meta["residual_sha"])
        rt.select("r46_no_both", self.g, self.a, forbidden)
        rt.select("r46_rank_only", self.g, forbidden, self.r)
        # Column 9 is isolated even though its outgoing row resembles every other row.
        directed = np.ones_like(self.g)
        directed[:, 9] = 0
        np.fill_diagonal(directed, 1.)
        seq, _ = rt.select("r46_plain_only", directed, forbidden)
        self.assertEqual(seq[:4].tolist(), [9, 0, 1, 2])

    def test_mapping_and_equal_prototype_fallback(self):
        tied = np.ones_like(self.g)
        isolated = tied.copy()
        isolated[11, :] = isolated[:, 11] = 0.
        isolated[11, 11] = 1.
        # Completely tied original distances erase the residual ordering.
        mapped = rt.select("r46_rank_only", tied, forbidden, isolated)[0]
        raw = rt.select("r46_raw_only", tied, forbidden, isolated)[0]
        self.assertEqual((mapped[0], raw[0]), (0, 11))
        # Completely tied residual distances fall back to the original distances.
        mapped = rt.select("r46_rank_only", isolated, forbidden, tied)[0]
        np.testing.assert_array_equal(mapped, farthest(isolated))

    def test_coverage_uses_replaced_gram(self):
        ordinary = np.eye(N, dtype=F)
        raw = ordinary.copy()
        raw[0, 1] = raw[1, 0] = .45
        a = np.zeros(N, F)
        a[:3] = [2., 1., .75]
        # Slot 1 scores .55 + 2 = 2.55 before coverage. The positive .45
        # neighbour gain reduces it by .18, below slot 2's 2.50.
        on, meta = rt.select("r46_raw_fixed", ordinary, a, raw)
        off, _ = rt.select("r46_raw_off", ordinary, a, raw)
        self.assertEqual(on[:2].tolist(), [0, 2])
        self.assertEqual(off[:2].tolist(), [0, 1])
        self.assertEqual(meta["coverage_mode"], "raw")
        self.assertFalse(meta["residual_cover"])

    def test_reject_bad_inputs(self):
        for arm in rt.ALL:
            self.assertEqual(rt.needs(arm), rt.lc.needs(rt.PARENT))
        with self.assertRaises(KeyError):
            rt.select("unlisted", self.g, self.a, self.r)
        with self.assertRaises(ValueError):
            rt.select(rt.CHECK, self.g, self.a)
        with self.assertRaises(ValueError):
            rt.select("r46_raw_only", self.g, self.a, self.r.T)
        with self.assertRaises(ValueError):
            rt.select("r46_no_cover", self.g, self.a, self.r, k=72)


class Query:
    def __init__(self, high):
        self.maps = np.full((4, N), 2. if high else 0., dtype=F)
        self.gram = np.eye(N, dtype=F)
        self.bank = object()
        self.reads = 0

    @property
    def residual(self):
        self.reads += 1
        return np.ones_like(self.gram)


class Worker(unittest.TestCase):
    def test_shared_gate_and_residual_path(self):
        fit = dict(layers=(np.zeros((1, 4, 1)), np.ones((1, 4, 1))),
                   mad=(np.zeros(1), np.ones(1)))
        for high in (False, True):
            f = Query(high)
            if high:
                expected = rt.joint.select(f.maps[0], f.gram, K, "joint")[0]
            with patch.object(rt.lc, "_fit", return_value=(fit, 0)) as call:
                for arm in ("r46_plain_only", "r46_no_both"):
                    _, info = rt.pick(f, arm)
                    self.assertFalse(info["residual_used"])
                    self.assertIsNone(info["residual_sha"])
                self.assertEqual(f.reads, 0)
                for arm in rt.ALL:
                    actual, info = rt.pick(f, arm)
                    self.assertEqual(info["branch"], "H" if high else "L")
                    self.assertEqual(info["gram_sha"], rt.row_signature(f.gram))
                    self.assertEqual(info["maps_sha"], rt.row_signature(f.maps))
                    self.assertTrue(set(rt.TRACE) <= info.keys())
                    if high:
                        self.assertEqual(info["action"], rt.lc.JOINT)
                        self.assertIsNone(info["residual_sha"])
                        np.testing.assert_array_equal(actual, expected)
                    else:
                        target, meta = rt.select(arm, f.gram, f.maps[0], np.ones_like(f.gram))
                        np.testing.assert_array_equal(actual, target)
                        self.assertTrue(all(info[k] == v for k, v in meta.items()))
                call.assert_called_once()
                self.assertEqual(f.reads, 0 if high else 1)
                f.bank = object()
                with self.assertRaises(ValueError):
                    rt.pick(f, rt.CHECK)


if __name__ == "__main__":
    unittest.main()
