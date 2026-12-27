"""R76. Synthetic CPU trajectories. Requires the prebuilt R12 and R76 kernels."""
import hashlib
import json
import unittest

import numpy as np

import joint
import source_penalty as sp


class SourcePenalty(unittest.TestCase):
    def check(self, a, g, k, mode):
        order, info, data = sp.trace(a, g, k, mode)
        want, summary, expected = sp.trace(a, g, k, mode, oracle=True)
        np.testing.assert_array_equal(order, want)
        self.assertEqual(info, summary)
        self.assertEqual(data.keys(), expected.keys())
        for key in data:
            np.testing.assert_array_equal(data[key], expected[key], err_msg=key)
        json.dumps(info, allow_nan=False)
        self.assertEqual(order.dtype, np.int64)
        self.assertEqual(len(set(order)), k)
        self.assertEqual(order[0], a.argmax())
        self.assertEqual(info["steps"], min(k, 2) if mode in sp.FROZEN else k)
        self.assertEqual(info["source_steps"], k if mode == "rotate" else 0)
        self.assertEqual(info["a_lt_d"]+info["a_eq_d"]+info["a_gt_d"], k-1)
        self.assertEqual(len(data["offset"]), k-1)
        offsets = a if mode == "target" else data["offset"]
        self.assertEqual(info["offset_sha"], hashlib.sha256(offsets.tobytes()).hexdigest())
        self.assertTrue(np.all(np.diff(data["score"]) <= 0))
        self.assertTrue(np.all(data["final"][order] == 0))
        self.assertTrue(np.all(data["discount"] >= 0))
        self.assertEqual(data["affected"][-1], 0)
        self.assertEqual(data["decrease"][-1], 0)
        self.assertAlmostEqual(a.sum(dtype=np.float64), info["final_cost"] + info["decrease"]
                               + data["score"].sum(dtype=np.float64), places=9)
        if info["nonpositive"]:
            first = info["first_nonpositive"]
            self.assertEqual(first+info["nonpositive"], k+1)
            self.assertTrue(np.all(data["score"][first-1:] <= 0))
            self.assertEqual(info["remaining_positive"], 0)
        else:
            self.assertIsNone(info["first_nonpositive"])
        if mode not in ("source", "rotate"):
            self.assertEqual(info["farther"], 0)
        return order, info, data

    def test_full_image_and_joint_witness(self):
        rng = np.random.default_rng(76)
        x = rng.normal(size=(600, 64)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        g = x[:576] @ x[:576].T
        a = np.float32(1)-(x[:576] @ x[576:].T).max(axis=1)
        # Perturb a single row, not its transpose.
        g[a.argmax(), :7] = np.linspace(-1.2, 1.2, 7, dtype=np.float32)
        a.flags.writeable = g.flags.writeable = False
        records = {mode: self.check(a, g, 192, mode) for mode in sp.MODES}
        source, _, src = records["source"]
        for mode in ("peak", "frozen", "rotate"):
            np.testing.assert_array_equal(records[mode][0][:2], source[:2])
        np.testing.assert_array_equal(src["offset"], a[source[:-1]])
        rot = records["rotate"][2]["offset"]
        np.testing.assert_array_equal(rot, a[source[np.r_[0, 96:191, 1:96]]])
        np.testing.assert_array_equal(np.sort(rot), np.sort(src["offset"]))
        self.assertTrue(np.all(records["target"][2]["offset"] == -1))
        for mode, old in (("joint", "joint"), ("joint_frozen", "frozen")):
            order, info, _ = records[mode]
            expected, stats = joint.select(a, g, 192, old, inspect=True)
            np.testing.assert_array_equal(order, expected)
            for key, value in stats.items():
                self.assertEqual(info[key], value)
        for mode in sp.MODES:
            short, _ = sp.select(a, g, 72, mode)
            if mode != "rotate":
                np.testing.assert_array_equal(short, records[mode][0][:72])
            else:
                np.testing.assert_array_equal(short, sp.reference(a, g, 72, mode)[0])

    def test_strict_farther_and_adjusted_tie(self):
        a = np.array([1., .5, .375], np.float32)
        g = np.eye(3, dtype=np.float32)
        g[0, 1:] = [-.875, .125]
        for d, strict in ((.625, 1), (.375, 0), (.875, 0)):
            g[1, 2] = 1.-d
            order, info, data = self.check(a, g, 3, "source")
            self.assertEqual(order.tolist(), [0, 1, 2])
            self.assertEqual(data["source"][2], 0)
            self.assertEqual(data["source_step"][2], 1)
            self.assertEqual(data["source_d"][2], .875)
            self.assertEqual(data["nearest"][2], d)
            self.assertEqual(info["last_score"], -.125)
            self.assertEqual(info["farther"], strict)
            self.assertEqual(data["farther"][2], strict)

    def test_real_and_active_prefix(self):
        a = np.array([1., .75, .5, .25], np.float32)
        g = np.eye(4, dtype=np.float32)
        g[0, 1:] = [-.75, -.625, -.5]
        g[1, 2:] = [.875, -.5]
        order, info, data = self.check(a, g, 3, "source")
        self.assertEqual(order.tolist(), [0, 1, 3])
        self.assertEqual(data["affected"].tolist(), [0, 1, 0])
        self.assertEqual(info["decrease"], 1.125)
        self.assertEqual(info["final_cost"], -.625)
        self.assertEqual(info["joint_cost"], .125)
        self.assertEqual(data["cap"].tolist(), [-1, 0, -1])
        frozen, _, trace = self.check(a, g, 3, "frozen")
        self.assertEqual(frozen.tolist(), [0, 1, 2])
        self.assertEqual(trace["nearest"][2], .125)
        self.assertEqual(trace["active_d"][2], 1.625)
        self.assertEqual(trace["nearest_cost"][2], .625)
        self.assertEqual(trace["offset"].tolist(), [1., -1.])
        self.assertEqual(trace["source_step"].tolist(), [0, 1, 1])

    def test_fp32_order_and_orientation(self):
        a = np.array([1., .75, .5, .25], np.float32)
        g = np.eye(4, dtype=np.float32)
        g[0, 1:] = [1.01, -1.01, 2.**-26]
        order, info, data = self.check(a, g, 4, "frozen")
        self.assertEqual(order.tolist(), [0, 2, 3, 1])
        self.assertEqual(data["proposal"].tolist(), [-1., 1., 0., -1.])
        self.assertEqual(info["first_nonpositive"], 3)
        self.assertEqual(info["negative"], 1)
        self.assertNotEqual(sp.select(a, g.T, 4, "frozen")[0].tolist(), order.tolist())

    def test_duplicates_and_all_negative(self):
        g = np.ones((6, 6), np.float32)
        a = np.full(6, 2., np.float32)
        for mode in sp.MODES:
            order, info, _ = self.check(a, g, 5, mode)
            self.assertEqual(order.tolist(), list(range(5)))
            self.assertEqual(info["negative"], 0 if mode.startswith("joint") else 4)
            self.assertEqual(info["first_nonpositive"], 2)
            _, empty, _ = self.check(a*0, g, 1, mode)
            self.assertEqual(empty["first_nonpositive"], 1)
            self.assertEqual(empty["nonpositive"], 1)

    def test_small_tied_and_asymmetric(self):
        rng = np.random.default_rng(4176)
        for n in (1, 2, 4, 11, 18):
            a = rng.integers(0, 9, size=n).astype(np.float32)/np.float32(4)
            g = rng.integers(-5, 6, size=(n, n)).astype(np.float32)/np.float32(4)
            for mode in sp.MODES:
                self.check(a, g.T, n, mode)

    def test_validation(self):
        a = np.array([.5, 1.], np.float32)
        g = np.eye(2, dtype=np.float32)
        for solver in (sp.select, sp.reference):
            for x, y in ((a-1, g), (a+2, g), (a.reshape(-1, 1), g), (a, g[:, :1]),
                         (a.astype(float), g), (a, g.astype(float)), (a, np.full_like(g, np.inf)),
                         (np.full_like(a, np.nan), g)):
                with self.assertRaises(ValueError):
                    solver(x, y, 2, "source")
            for k in (0, 3, False):
                with self.assertRaises(ValueError):
                    solver(a, g, k, "source")
            with self.assertRaises(ValueError):
                solver(a, g, 2, "unknown")


if __name__ == "__main__":
    unittest.main()
