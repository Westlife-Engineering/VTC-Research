"""E003 native-trajectory CPU checks with synthetic 24x24 grids only."""

import unittest

import numpy as np

from tracks import SIMPLE, LOW_FIXED, LOW_LINEAR, SIDE, UP_RANK, UP_BASE, native, select
from e007.select import rank_scale


def forbidden():
    raise AssertionError("accessed an unnecessary signal")


def normalized_gram(rng):
    v = rng.standard_normal((576, 16)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v @ v.T


def concentrated_case(seed):
    # All visual rows coincide. Each residual direction has a common component
    # i/576 and an orthogonal component unique to row i.
    x = np.arange(576, dtype=np.float32) / 576
    r = np.outer(x, x)
    np.fill_diagonal(r, 1)
    a = np.random.default_rng(seed).random(576, dtype=np.float32)
    return np.ones_like(r), a, r


class TracksTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.g = normalized_gram(rng)
        cls.r = normalized_gram(rng)
        cls.a = rng.random(576, dtype=np.float32)
        for arr in (cls.g, cls.r, cls.a):
            arr.setflags(write=False)

    def test_native_identity(self):
        for k in (192, 72):
            for action in (LOW_FIXED, LOW_LINEAR, SIDE, UP_RANK, UP_BASE, None):
                with self.subTest(k=k, action=action):
                    expected, truth = native.select(action, (24, 24), k, self.g, self.a, self.r, trace=True)
                    rows, info = select(action, k, self.g, self.a, self.r, trace=True)
                    np.testing.assert_array_equal(rows, expected)
                    self.assertEqual(info, truth)
                    self.assertEqual(rows.dtype, np.int64)
                    self.assertEqual(rows.shape, (k,))
                    self.assertTrue(np.all((rows >= 0) & (rows < 576)))
                    self.assertEqual(len(set(rows)), k)

    def test_simple_reconstructs_every_single_track(self):
        original = dict(native.PARAMETERS)
        for arm, (weight, schedule, rd, rc) in original.items():
            rows, _ = select(SIMPLE, 192, self.g, self.a, self.r, weight=weight, schedule=schedule,
                             residual_distance=rd, residual_cover=rc)
            truth, _ = native.select(arm, (24, 24), 192, self.g, self.a, self.r)
            np.testing.assert_array_equal(rows, truth)
        self.assertEqual(native.PARAMETERS, original)

    def test_dual_boundary_and_fixed_continuation(self):
        for k, width, cutoff, seed in ((192, 178, 4, 2), (72, 67, 2, 9)):
            g, a, r = concentrated_case(seed)
            original, info = select(None, k, g, a, r, trace=True)
            truth, meta = native.select(None, (24, 24), k, g, a, r, trace=True)
            self.assertEqual(info, meta)
            np.testing.assert_array_equal(original, truth)
            self.assertEqual(info["prefix"], width)
            self.assertEqual(info["disagreement_cutoff"], cutoff)
            self.assertEqual(info["x"], cutoff)
            self.assertEqual(info["action"], UP_BASE)
            for forced in (UP_BASE, UP_RANK):
                rows, fixed = select(None, k, g, a, r, fixed_winner=forced, trace=True)
                solo, _ = select(forced, k, g, a, r)
                np.testing.assert_array_equal(rows, solo)
                self.assertEqual(fixed["online_action"], UP_BASE)
                self.assertEqual(fixed["prefixes"], info["prefixes"])
                self.assertEqual(fixed["steps"], k + width)
                self.assertEqual(fixed["tracks"][forced], k)
                self.assertEqual(sum(fixed["tracks"].values()), k + width)

            # Disabling residual coverage collapses the trajectories. A forced
            # original winner preserves its name, but the new gate picks UP_RANK.
            auto, changed = select(None, k, g, a, forbidden, residual_cover=False)
            fixed, locked = select(None, k, g, a, forbidden, residual_cover=False,
                                   fixed_winner=info["action"])
            self.assertEqual(changed["x"], 0)
            self.assertEqual(changed["action"], UP_RANK)
            self.assertEqual(locked["action"], UP_BASE)
            self.assertEqual(locked["online_action"], UP_RANK)
            np.testing.assert_array_equal(fixed, auto)

    def test_distinct_effects(self):
        for arm, option in ((LOW_FIXED, dict(residual_distance=False)),
                            (UP_RANK, dict(residual_cover=False)),
                            (LOW_FIXED, dict(schedule="off")),
                            (LOW_FIXED, dict(schedule="linear")),
                            (UP_BASE, dict(weight=2))):
            original, _ = select(arm, 192, self.g, self.a, self.r)
            variant, _ = select(arm, 192, self.g, self.a, self.r, **option)
            self.assertFalse(np.array_equal(original, variant))
            if "schedule" in option or "residual_cover" in option:
                self.assertEqual(original[0], variant[0])

    def test_raw_local_and_penalty(self):
        g, raw, _ = concentrated_case(42)
        local, fallback = rank_scale(-raw, np.sort(raw, kind="stable"), raw)
        self.assertEqual(fallback, 0)
        for a in (local, raw):
            rows, _ = select(SIDE, 72, g, lambda: a, forbidden)
            self.assertEqual(rows[0], a.argmax())
            np.testing.assert_array_equal(rows, np.argsort(-a, kind="stable")[:72])
        self.assertNotEqual(raw.argmax(), local.argmax())
        identity = np.eye(576, dtype=np.float32)
        # No positive spatial similarity means no positive coverage to penalize.
        base, _ = select(UP_BASE, 72, identity, raw, forbidden, schedule="off")
        for mode in ("fixed", "linear"):
            other, _ = select(UP_RANK, 72, identity, raw, self.r, schedule=mode)
            np.testing.assert_array_equal(base, other)

    def test_lazy_signals(self):
        for arm, opts in ((SIDE, {}), (UP_BASE, {}), (UP_RANK, {"schedule": "off"}),
                          (LOW_FIXED, {"residual_distance": False}),
                          (LOW_LINEAR, {"residual_distance": False, "residual_cover": False}),
                          (None, {"schedule": "off"})):
            select(arm, 72, self.g, self.a, forbidden, **opts)
        one = np.ones_like(self.g)
        rows, _ = select(SIMPLE, 72, one, forbidden, forbidden, weight=0)
        np.testing.assert_array_equal(rows, np.arange(72))
        calls = []

        def load_once():
            calls.append(1)
            return self.r

        select(None, 72, self.g, self.a, load_once, residual_distance=True)
        self.assertEqual(calls, [1])

    def test_invalid_inputs(self):
        for arm, k, kwargs in ((SIDE, 0, {}), (SIDE, 577, {}), (SIMPLE, 192, {}),
                               ("bad", 192, {}), (SIDE, 72, {"schedule": "bad"}),
                               (UP_RANK, 192, {"fixed_winner": UP_BASE}),
                               (None, 72, {"fixed_winner": LOW_FIXED}),
                               (SIDE, 72, {"residual_cover": True}),
                               (SIDE, 72, {"weight": np.nan}), (SIDE, 72, {"weight": -1}),
                               (LOW_LINEAR, 72, {"residual_distance": 1})):
            with self.assertRaises(ValueError):
                select(arm, k, forbidden, forbidden, forbidden, **kwargs)
        for g, a, r in ((self.g.T, self.a, self.r), (self.g, self.a[:-1], self.r),
                        (self.g, self.a.astype(float), self.r), (self.g, self.a, None),
                        (self.g, self.a, self.r[:-1]), (self.g, self.a, self.r * np.nan)):
            with self.assertRaises(ValueError):
                select(LOW_LINEAR, 72, g, a, r)
        for key in ("label", "id", "mask", "score"):
            with self.assertRaises(TypeError):
                select(SIDE, 72, self.g, self.a, **{key: True})


if __name__ == "__main__":
    unittest.main()
