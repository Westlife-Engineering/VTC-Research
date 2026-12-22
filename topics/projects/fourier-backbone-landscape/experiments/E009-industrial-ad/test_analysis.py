import copy
import unittest

import numpy as np

from analysis import (
    ArmOrder, METHODS, SELECTORS, analyze, highest_roc_interpolation, parse_rows,
)


def image(sid, score, *, split="test", area=None, defective=False, group=None, category="c"):
    tiny = area is not None and area < .0025
    return [
        dict(
            dataset="VisA", split=split, id=sid, category=category, group_id=group or sid,
            method=method, score=score[index] if isinstance(score, list) else score,
            threshold=0., alarm=(score[index] if isinstance(score, list) else score) > 0.,
            tokens=576 if method == "Vanilla" else 256, label=int(defective),
            tiny=tiny, area=area, defect_type="scratch" if defective else None,
            aspect=1.5 if area is not None else None,
            components=1 if area is not None else None,
            centroid=[.1, .5] if area is not None else None,
            largest_fraction=area, gt_count=4 if area is not None else None,
            covered=index % 3 * 2 if method in SELECTORS and area is not None else None,
            energy=.7 if method == "Fourier" else None,
            energy_ac=None, rms=.2 if method == "Fourier" else None,
        )
        for index, method in enumerate(METHODS)
    ]


def joined():
    blocks = [
        image("calibrate-a", -1., split="cal"),
        image("calibrate-b", 0., split="cal"),
        image("normal", [-2., 1., -2., -2., -2., 1.]),
        image("tiny-a", [1., -1., 1., 1., 1., 1.], defective=True, area=.0001),
        image("tiny-b", [1., 1., 1., 1., 1., -1.], defective=True, area=.0005),
        image("larger", [0., 0., 1., 1., 1., 1.], defective=True, area=.0025),
        image("missing-mask", [1., -1., -1., -1., -1., 1.], defective=True),
    ]
    return [row for block in blocks for row in block]


class AnalysisTests(unittest.TestCase):
    def test_interpolation_uses_highest_point_at_both_fp_counts(self):
        # At 5% FPR, 19 negatives give a target of 0.95 FP. The first FP
        # ties at score 3 with one larger anomaly. At 1 FP, score 2 adds
        # a tiny anomaly. Both groups use the same weight of 0.95.
        cal = np.array([0.])
        scores = np.array([5., 3., 3., 2.] + [0.] * 18)
        labels = np.array([1, 0, 2, 1] + [0] * 18)
        weights = np.ones((2, len(scores)), dtype=np.int32)
        weights[1, -1] = 2  # Exactly 5% corresponds to the upper endpoint.
        order = ArmOrder.from_scores(cal, scores, labels)
        expected = np.array([[1.95, 2.90], [2., 3.]])
        np.testing.assert_allclose(highest_roc_interpolation(order, weights, np.array([19, 20])),
                                   expected)

    def test_full_analysis_reconciles_scores_transitions_and_diagnostics(self):
        result = analyze(joined(), repetitions=31)
        main = {row["method"]: row for row in result["main_results"]}
        full = next(row for row in result["paired_comparison"] if row["category"] == "ALL"
                    and row["subset"] == "all_anomalies" and row["method"] == "P61"
                    and row["reference"] == "Fourier")
        tiny = next(row for row in result["paired_comparison"] if row["category"] == "ALL"
                    and row["subset"] == "tiny_anomalies" and row["method"] == "P61"
                    and row["reference"] == "Fourier")
        self.assertEqual((main["Vanilla"]["tp"], main["Vanilla"]["fn"]), (3, 1))
        self.assertEqual(main["Fourier"]["n_tiny"], 2)
        self.assertEqual((main["Fourier"]["tiny_tp"], main["P61"]["tiny_tp"]), (1, 1))
        self.assertEqual((main["P61"]["fp"], main["P61"]["tn"]), (1, 0))
        self.assertEqual((full["both_detected"], full["lost"], full["recovered"], full["both_missed"]),
                         (0, 1, 3, 0))
        self.assertEqual(full["net_gain"], 2)
        self.assertEqual(tiny["delta_tiny_recall_pp"], 0.)
        tiny_union = next(row for row in result["complementarity"] if row["subset"] == "tiny_anomalies")
        self.assertEqual(tiny_union["union_pct"], 100.)
        normal_union = next(row for row in result["complementarity"] if row["subset"] == "normals")
        self.assertEqual((normal_union["both"], normal_union["union_pct"]), (1, 100.))
        self.assertTrue(all(row["reps"] == 31 for row in result["confidence_intervals"]))
        sizes = [row for row in result["defect_size"] if row["method"] == "Vanilla"]
        self.assertEqual([row["n"] for row in sizes], [1, 1, 1, 0, 0])
        self.assertIsNone(sizes[-1]["recall_pct"])
        fourier = [r for r in result["fourier_diagnostics"] if r["category"] == "ALL"
                   and r["subset"] == "normals" and r["decision"] == "alarmed"]
        self.assertEqual({r["metric"]: r["n_missing"] for r in fourier},
                         {"energy": 0, "energy_ac": 1, "rms": 0})
        ap_coverage = next(r for r in result["coverage"] if r["category"] == "ALL"
                           and r["method"] == "AP" and r["subset"] == "all_anomalies")
        self.assertEqual((ap_coverage["n"], ap_coverage["n_with_coverage"], ap_coverage["omitted"]),
                         (4, 3, 3))

    def test_frozen_threshold_recomputed_and_ties_are_quiet(self):
        rows = joined()
        for row in rows:
            row["threshold"] = -1.
            row["alarm"] = row["score"] > row["threshold"]
        with self.assertRaisesRegex(ValueError, "disagrees with calibration"):
            analyze(rows, repetitions=1)
        rows = joined()
        rows[6]["alarm"] = True
        with self.assertRaisesRegex(ValueError, "alarm disagrees"):
            parse_rows(rows)

    def test_rejects_bad_joins_and_group_leakage(self):
        rows = joined()
        mismatched = copy.deepcopy(rows)
        mismatched[1]["id"] = "different id"
        with self.assertRaisesRegex(ValueError, "metadata disagrees"):
            parse_rows(mismatched)
        with self.assertRaisesRegex(ValueError, "out-of-order"):
            parse_rows(rows[1:])
        with self.assertRaisesRegex(ValueError, "duplicate sample"):
            parse_rows(rows + rows[:6])
        rows[-6:] = image("leak", -1., group="calibrate-a")
        with self.assertRaisesRegex(ValueError, "crosses a split"):
            parse_rows(rows)

    def test_identical_methods_have_exact_paired_zero_interval(self):
        rows = joined()
        for start in range(0, len(rows), len(METHODS)):
            first = rows[start]
            for row in rows[start:start + len(METHODS)]:
                row.update(score=first["score"], alarm=first["alarm"])
        tables = analyze(rows, repetitions=31)
        main = [row for row in tables["main_results"] if row["method"] != "Vanilla"]
        self.assertTrue(all(row["macro_auroc_pct_compressed_rank"] == 1 for row in main))
        paired_ci = [row for row in tables["confidence_intervals"] if row["reference"] == "Vanilla"
                     and row["metric"] == "delta_auroc_pp"]
        self.assertTrue(all((row["lower"], row["upper"], row["valid_reps"]) == (0., 0., 31)
                            for row in paired_ci))


if __name__ == "__main__":
    unittest.main()
