"""Synthetic CPU checks of the N4 transformation and operation gate."""
import json
import unittest

import numpy as np
from PIL import Image

from e002 import inc_photometry as n1, inc_tone as tone
from e002.images import resized_digest


def stripes(sd):
    x = np.full((672, 672, 3), 128, np.uint8)
    x[::2] += np.asarray(sd, np.uint8)
    x[1::2] -= np.asarray(sd, np.uint8)
    return x


class Tone(unittest.TestCase):
    def test_exact_n1(self):
        x = np.random.default_rng(12).integers(0, 256, (672, 672, 3), dtype=np.uint8)
        x[:224] = 0
        np.testing.assert_array_equal(tone.moments(x)[0], n1.moments(x))
        self.assertEqual(tone.pixel_hash(x), resized_digest(Image.fromarray(x)))
        for bad in (x[:-1], x.astype(np.float32)):
            with self.assertRaises(ValueError):
                tone.transform(bad, x)

    def test_identity(self):
        x = stripes([0, 32, 80])
        Q, R, p = tone.transform(x, x)
        self.assertEqual(p["t"], [1., 1., 1.])
        self.assertFalse(p["eligible"])
        for state in "O01":
            for arm in (Q, R):
                np.testing.assert_array_equal(arm[state], x)
            self.assertEqual(p["Q"][state]["changed"], 0)
        self.assertIsNone(p["arms"]["OO"]["ratio"])
        json.dumps(p, allow_nan=False)

    def test_crossover(self):
        q, r = stripes([100, 90, 0]), stripes([90, 100, 0])
        Q, R, p = tone.transform(q, r)
        np.testing.assert_allclose(p["t"], [.9, .9, 1.], atol=1e-15)
        self.assertTrue(p["passed"])
        np.testing.assert_array_equal(Q["0"], stripes([90, 81, 0]))
        np.testing.assert_array_equal(R["0"], stripes([81, 90, 0]))
        np.testing.assert_array_equal(Q["1"], R["0"])
        np.testing.assert_array_equal(R["1"], Q["0"])
        for state in tone.ARMS:
            a, b = Q[state[0]], R[state[1]]
            rms, rgb = n1.offsets(n1.moments(a), n1.moments(b))
            v = p["arms"][state]
            self.assertEqual(v["contrast"], rms[1])
            self.assertEqual(v["contrast_rgb"], rgb[1].tolist())
        json.dumps(p, allow_nan=False)

    def test_swap_and_limits(self):
        q, r = stripes([83, 0, 91]), stripes([0, 65, 89])
        q[:224] = [255, 0, 255]
        r[:224] = [255, 0, 255]
        Q, R, p = tone.transform(q, r)
        A, B, s = tone.transform(r, q)
        self.assertEqual(p["capped"], [True, True, False])
        self.assertEqual(p["t"][:2], [.8, .8])
        self.assertEqual(p["t"], s["t"])
        self.assertFalse(p["passed"])
        for arm, mirror, X, Y in (("Q", "R", Q, B), ("R", "Q", R, A)):
            self.assertEqual(p[arm], s[mirror])
            for state in "O01":
                np.testing.assert_array_equal(X[state], Y[state])
                z = p[arm][state]
                self.assertEqual(z["clipped"], 0)
                self.assertEqual(z["sha256"], resized_digest(Image.fromarray(X[state])))
                delta = X[state].astype(np.float64) - X["O"]
                self.assertEqual(z["changed"], np.count_nonzero(delta))
                np.testing.assert_allclose(z["mean_drift"], delta.mean((0, 1)))
                self.assertEqual(z["mae"], np.abs(delta).mean())
                self.assertEqual(z["rms"], np.sqrt((delta**2).mean()))
        for state in tone.ARMS:
            self.assertEqual(p["arms"][state]["contrast"], s["arms"][state[::-1]]["contrast"])

    def test_rounding(self):
        x = stripes([1, 3, 5])
        Q, _, _ = tone.render(x, tone.moments(x)[0], np.full(3, .5), np.zeros(3, bool))
        np.testing.assert_array_equal(Q["0"], stripes([0, 2, 2]))

    def test_largest_gain_on_zero_plateau(self):
        # 300 cells have zero SD on both sides. The remaining 276 straddle
        # 0.9, so the strong-minus-weak median is zero up to and including 0.9.
        q, r = stripes(100), stripes(90)
        q[:12*28] = r[:12*28] = 128
        q[12*28:13*28, :12*28] = r[12*28:13*28, :12*28] = 128
        # 300 flat cells would keep d=0 for all gains. Make 15 of them
        # strictly positive, so 285 ties plus 15 positives remain at low t.
        q[:28, :15*28] = stripes(20)[:28, :15*28]
        _, _, p = tone.transform(q, r)
        np.testing.assert_allclose(p["t"], [.9]*3, atol=1e-15, rtol=0.)

    def test_gate_counts(self):
        def group(passed, total):
            return [dict(support="R1", side="V", eligible=i < total, passed=i < passed,
                         capped=[False]*3, checks={a: True for a in tone.ARMS[1:]})
                    for i in range(total + 20)]
        for passed, total, expected in ((39, 40, False), (40, 80, False), (40, 79, True)):
            record = next(tone.summarize(group(passed, total)))
            self.assertEqual(record["gate"], expected)
            self.assertEqual(record["eligible"], total)
            self.assertEqual(record["passed"], passed)
