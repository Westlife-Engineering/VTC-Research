"""CPU tests for the E006 complete factor cross and its paired intervals."""

from collections import Counter
import unittest

import numpy as np

import statistics6
from extension.contrasts import (
    FACTOR_CELLS, METRICS, _family_radius, _inventory, _metrics_tables, summarize,
)
from test_stats6 import lookup, sample


def synthetic_values(cell):
    d, a, lam, beta, c = cell
    d, a = int(d == "res"), ("base", "mid", "ap").index(a)
    active, linear, rank = (int(value) for value in (beta != "off", beta == "linear", c == "rank"))
    return (10 + d + a + lam + d * (a - 1) * (lam - 2)
            + 3 * linear + rank * (1 + 2 * d) + 5 * linear * rank + active * (-a + lam / 2))


class FactorAlgebraTests(unittest.TestCase):
    def setUp(self):
        self.inventory = tuple(_inventory({cell: i for i, cell in enumerate(FACTOR_CELLS)}))
        data = np.array([[synthetic_values(cell) for cell in FACTOR_CELLS]], dtype=np.float64)
        self.effects, self.backgrounds = _metrics_tables(
            "VisA", dict.fromkeys(METRICS, data), self.inventory,
        )

    def test_inventory_all_axes_no_duplicate_cells_or_off_coverage(self):
        self.assertEqual(len(set(FACTOR_CELLS)), 90)
        self.assertEqual(Counter(cell[3] == "off" for cell in FACTOR_CELLS), {True: 18, False: 72})
        summary = Counter((contrast.section, len(contrast.changes)) for contrast in self.inventory)
        self.assertEqual(summary, {("active", 1): 9, ("active", 2): 30, ("off", 1): 7,
                                   ("off", 2): 15, ("activation", 1): 4, ("activation", 2): 28})
        self.assertEqual(Counter(row["section"] for row in self.effects),
                         {"active": 195, "off": 110, "activation": 160})
        self.assertEqual(len(self.backgrounds), 927)
        combined = {(r["effect_id"], r["D"], r["A"], r["lambda"], r["beta"], r["C"])
                    for r in self.backgrounds}
        self.assertEqual(len(combined), 927)
        off = [r for r in self.backgrounds if r["effect_id"].startswith("off:")]
        self.assertEqual(len(off), 81)
        self.assertTrue(all(r["beta"] == "off" and r["C"] is None for r in off))
        active_two_axis = [spec for spec in self.inventory
                           if spec.section == "active" and len(spec.changes) == 2]
        self.assertEqual(len({tuple(change.axis for change in spec.changes)
                              for spec in active_two_axis}), 10)

    def test_difference_in_differences_averages_and_sign_flip(self):
        effect_id = "active:D=base>res:lambda=2>4"
        row = lookup(self.effects, effect_id=effect_id, metric="micro_tp")
        self.assertEqual((row["point"], row["background_min"], row["background_max"]), (0, -2, 2))
        self.assertEqual((row["background_negative"], row["background_zero"],
                          row["background_positive"]), (4, 4, 4))
        self.assertTrue(row["direction_flip"])
        self.assertEqual(row["family_size"], 73)
        for a, expected in (("base", -2), ("mid", 0), ("ap", 2)):
            self.assertEqual(lookup(self.backgrounds, effect_id=effect_id, A=a, beta="linear",
                                    C="rank")["micro_tp_point"], expected)
        coverage = lookup(self.effects, effect_id="active:beta=fixed>linear:C=base>rank", metric="tp")
        self.assertEqual((coverage["point"], coverage["backgrounds"]), (5, 18))
        off = lookup(self.effects, effect_id="off:D=base>res:A=base>ap", metric="fp")
        self.assertAlmostEqual(off["point"], 16 / 3)
        self.assertEqual((off["background_min"], off["background_max"]), (0, 12))

    def test_activation_matches_off_by_background_and_moderator(self):
        activation = "activation:suppression=off>fixed/rank"
        row = lookup(self.backgrounds, effect_id=activation, D="res", A="ap", **{"lambda": 4})
        self.assertEqual(row["tp_point"], 3)
        self.assertIsNone(row["C"])
        self.assertIsNone(row["beta"])
        row = lookup(self.effects, effect_id=activation, metric="tp")
        self.assertIsNone(row["family_size"])
        for contrast, expected in (("D=base>res", 2), ("A=base>mid", -1), ("lambda=4>8", 2)):
            row = lookup(self.effects, effect_id=f"{activation}:{contrast}", metric="tp")
            self.assertEqual(row["point"], expected)
            self.assertFalse(row["direction_flip"])

    def test_joint_radius_uses_one_maximum_per_complete_paired_draw(self):
        values = np.array([[4., -1.], [5., 2.], [2., 0.], [4., -1.], [99., np.nan]])
        radius, usable = _family_radius(values)
        self.assertEqual(usable, 3)
        self.assertAlmostEqual(radius, 2.9)
        values[0, 1] = np.nan
        self.assertEqual(_family_radius(values), (None, 0))


class FullBootstrapTests(unittest.TestCase):
    def test_registered_estimators_and_threshold_recalibration(self):
        cells = {cell: f"arm{i}" for i, cell in enumerate(FACTOR_CELLS)}
        arms = tuple(cells.values())
        cal = [sample(f"c{i:02}", "cal", group=f"c{i // 2:02}") for i in range(20)]
        test = [
            sample(f"t{i}", "test", label, group="mix" if i in (0, 4) else None)
            for i, label in enumerate((0, 0, 0, 0, 1, 1, 2, 2))
        ]
        base = np.array([16, 18, 19, 20, 17, 18, 19, 20], dtype=np.float64)
        residual = np.array([40, 36, 38, 30, 37, 41, 30, 39], dtype=np.float64)
        c_scores = np.column_stack([np.arange(20.) * (1 + int(c[0] == "res")) for c in cells])
        t_scores = np.column_stack([residual if c[0] == "res" else base for c in cells])
        frozen = statistics6.calibrate("VisA", cal, c_scores, arm_ids=arms)
        result = summarize("VisA", cal, c_scores, test, t_scores, arms, frozen.cuts, cells)
        meta = result["factor_analysis"][0]
        self.assertEqual((meta["cells"], meta["repetitions"], meta["seed"]), (90, 2000, 42))
        self.assertEqual(meta["calibration_sha256"], frozen.digest)
        self.assertEqual((meta["effects"], meta["backgrounds"], meta["family_size"]), (93, 927, 73))

        selected = [0, next(i for i, cell in enumerate(cells) if cell[0] == "res")]
        pair = tuple(arms[i] for i in selected)
        ca, te = c_scores[:, selected], t_scores[:, selected]
        original = statistics6.analyze(
            statistics6.calibrate("VisA", cal, ca, arm_ids=pair), cal, ca, test, te, all_pairs=True,
        )["all_pair_intervals"][0]
        self.assertEqual((original["left"], original["right"]), pair[::-1])
        for metric in METRICS:
            row = lookup(result["factor_effects"], effect_id="off:D=base>res", metric=metric)
            self.assertAlmostEqual(row["point"], original[f"{metric}_delta"])
            self.assertAlmostEqual(row["low"], original[f"{metric}_low"])
            self.assertAlmostEqual(row["high"], original[f"{metric}_high"])
            self.assertEqual(row["valid"], original[f"{metric}_valid"])
            zero = lookup(result["factor_effects"], effect_id="active:D=base>res:lambda=2>4",
                          metric=metric)
            self.assertEqual((zero["joint_low"], zero["joint_high"], zero["family_valid"]),
                             (0, 0, 2000))
        micro = lookup(result["factor_effects"], effect_id="off:D=base>res", metric="micro_tp")
        self.assertGreater(micro["high"], micro["low"])
        reordered = summarize("VisA", cal[::-1], c_scores[::-1, ::-1],
                              test[::-1], t_scores[::-1, ::-1], arms[::-1], frozen.cuts,
                              dict(reversed(tuple(cells.items()))))
        self.assertEqual(reordered["factor_effects"], result["factor_effects"])
        self.assertEqual(reordered["factor_background"], result["factor_background"])
        self.assertEqual(reordered["factor_analysis"][0]["cell_map_sha256"], meta["cell_map_sha256"])

        with self.assertRaisesRegex(ValueError, "exactly the 90"):
            summarize("VisA", cal, c_scores, test, t_scores, arms, frozen.cuts,
                      {cell: arm for cell, arm in cells.items() if arm != arms[0]})
        with self.assertRaisesRegex(ValueError, "distinct supplied"):
            summarize("VisA", cal, c_scores, test, t_scores, arms, frozen.cuts,
                      {**cells, FACTOR_CELLS[0]: arms[1]})
        with self.assertRaisesRegex(ValueError, "frozen cutoffs"):
            summarize("VisA", cal, c_scores, test, t_scores, arms, {"p": {}}, cells)
        overlap = [dict(test[0], group_id=cal[0]["group_id"]), *test[1:]]
        with self.assertRaisesRegex(ValueError, "share an ID or group"):
            summarize("VisA", cal, c_scores, overlap, t_scores, arms, frozen.cuts, cells)


if __name__ == "__main__":
    unittest.main()
