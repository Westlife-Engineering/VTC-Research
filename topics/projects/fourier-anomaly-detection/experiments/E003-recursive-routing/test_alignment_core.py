"""R78 synthetic CPU witnesses. No model, replay files or fitted quantities."""

import json
import unittest

import numpy as np

import alignment_core as ac


def fields(x, y):
    d = np.zeros((4, 576), dtype=np.float32)
    for i, value in x.items():
        d[0, i] = value
    for i, value in y.items():
        d[2, i] = value
    return d


class Alignment(unittest.TestCase):
    def check(self, d, group):
        got = ac.evaluate(d, group)
        self.assertEqual(got, ac.reference(d, group))
        json.dumps(got, allow_nan=False)
        f = ac.scores(d, group)
        np.testing.assert_array_equal(f, ac.scores(d, group, oracle=True))
        self.assertEqual(got["f0"], f[0])
        self.assertEqual(got["f_blind"], f[288])
        self.assertEqual(got["n_better"], int((f > f[0]).sum()))
        self.assertEqual(got["n_equal"], int((f == f[0]).sum())-1)
        self.assertEqual(got["pair"], not got["n_better"])
        self.assertEqual(got["pair"], got["gap"] >= 0)
        self.assertEqual(got["cheap"], got["cheap_gap"] >= 0)
        self.assertEqual(got["upper"], got["upper_gap"] == 0)
        self.assertEqual(got["single"], bool(got["n_shared"]))
        for prefix in ("", "blind_"):
            for key in ac.RULES:
                self.assertIs(type(got[prefix+key]), bool)
            self.assertLessEqual(got[prefix+"upper"], got[prefix+"pair"])
            self.assertLessEqual(got[prefix+"pair"], got[prefix+"cheap"])
        return got

    def test_r64_identity_roll_and_blind(self):
        rng = np.random.default_rng(78)
        for d in (rng.random((4, 576), dtype=np.float32),
                  rng.integers(0, 33, size=(4, 576)).astype(np.float32)/np.float32(16)):
            d.flags.writeable = False
            rows = ac.evaluate_all(d)
            f0 = np.sort(d.astype(np.float64).sum(axis=0))[-2:].sum()
            for group, (i, j, k, l) in ac.GROUPS.items():
                r = self.check(d, group)
                self.assertEqual(rows[group], r)
                self.assertEqual(r["f0"], f0)
                joint = np.roll(d, 288, axis=1)
                np.testing.assert_array_equal(ac.scores(joint, group), ac.scores(d, group))
                identity = ac.evaluate(joint, group)
                for key in ac.RULES:
                    if key != "cheap" or r["n_x"] == r["n_y"] == 1:
                        self.assertEqual(identity[key], r[key])
                shifted = d.copy()
                shifted[[k, l]] = np.roll(shifted[[k, l]], 288, axis=1)
                blind = ac.evaluate(shifted, group)
                for key in ac.RULES:
                    self.assertEqual(blind[key], r["blind_"+key])
                self.assertEqual(blind["align_shift"], r["blind_align_shift"])
                self.assertEqual(blind["f_align"], r["f_blind_align"])
                self.assertEqual(blind["f0"], r["f_blind"])
                self.assertEqual(blind["n_shared"], r["n_blind_shared"])

    def test_wraps_both_axes_and_sign(self):
        # From (23,23) to (0,0) the displacement is (1,1), not a flat +1.
        d = fields({575: 2, 552: 1}, {0: 2, 1: 1})
        r = self.check(d, "late")
        self.assertEqual((r["argmax_x"], r["argmax_y"]), (575, 0))
        self.assertEqual((r["align_shift"], r["best_shift"], r["other_shift"]), (25, 25, 25))
        self.assertEqual((r["f0"], r["f_align"], r["u"]), (4., 6., 6.))
        self.assertEqual(r["gap"], -2.)
        self.assertFalse(any(r[key] for key in ac.RULES))

    def test_all_ties(self):
        d = np.ones((4, 576), np.float32)
        r = self.check(d, "split")
        self.assertTrue(all(r[key] and r["blind_"+key] for key in ac.RULES))
        self.assertEqual((r["n_best"], r["n_other"], r["n_equal"]), (576, 575, 575))
        self.assertEqual((r["n_x"], r["n_y"], r["n_shared"]), (576, 576, 576))
        self.assertEqual((r["best_shift"], r["other_shift"], r["align_shift"]), (0, 1, 0))
        self.assertEqual(r["f0"], 8.)

    def test_shared_optimum_and_disjoint_single(self):
        # Two valid solutions can differ from the first two cells in a stable ranking.
        r = self.check(fields({0: 2, 1: 2, 2: 2}, {1: 2, 2: 2}), "late")
        self.assertEqual((r["argmax_x"], r["argmax_y"], r["n_shared"]), (0, 1, 2))
        self.assertTrue(r["upper"] and r["single"])
        r = self.check(fields({0: 2, 1: 1}, {0: 1, 1: 2}), "split")
        self.assertTrue(r["upper"])
        self.assertFalse(r["single"])
        r = self.check(fields({0: 2, 1: 1}, {0: 2, 22: 1}), "late")
        self.assertTrue(r["pair"])
        self.assertFalse(r["upper"])
        self.assertEqual(r["gap"], 0.)

    def test_common_roll_changes_tied_cheap_only(self):
        d = fields({0: 2, 288: 2, 24: 1.5}, {0: 2, 312: 1.5})
        shifted = np.roll(d, 288, axis=1)
        r = self.check(d, "late")
        s = self.check(shifted, "late")
        np.testing.assert_array_equal(ac.scores(d, "late"), ac.scores(shifted, "late"))
        self.assertEqual((r["n_x"], r["n_y"], r["n_shared"]), (2, 1, 1))
        self.assertEqual((r["f0"], r["f_blind"]), (6., 7.))
        self.assertTrue(r["cheap"] and r["single"])
        self.assertFalse(r["pair"] or s["cheap"])
        for key in ("pair", "upper", "single"):
            self.assertEqual(r[key], s[key])

    def test_fp64_before_adding_and_validation(self):
        d = fields({1: 1, 2: 1}, {3: 1})
        d[3, 2] = np.float32(2.**-24)
        self.assertEqual(ac.evaluate_all(d)["late"]["argmax_x"], 2)
        self.assertEqual(ac.evaluate_all(d)["split"]["f0"], 2.+2.**-24)
        for invalid in (d.T, d.astype(float), d[:, :-1], d-1, d+2,
                        np.full_like(d, np.nan), np.full_like(d, np.inf)):
            with self.assertRaises(ValueError):
                ac.evaluate_all(invalid)
        with self.assertRaises(ValueError):
            ac.evaluate(d, "unknown")


if __name__ == "__main__":
    unittest.main()
