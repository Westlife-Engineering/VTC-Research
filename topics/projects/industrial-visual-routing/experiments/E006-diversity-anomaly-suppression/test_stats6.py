"""CPU-only tests for E006 calibration and paired image-level statistics."""

from collections import defaultdict
import csv
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean
import tempfile
import unittest

import numpy as np

from statistics6 import (
    ARM_IDS, INDUSTRIAL, MATRIX, analyze, calibrate, read_calibration, write_calibration,
    write_tables, write_thresholds,
)
from stats_bootstrap6 import ArmOrder, groups_for, multiplicities
from stats_tables6 import comparisons, screening_rows, stability_rows


def sample(sid, split, label=0, *, category="p", group=None, dataset="VisA"):
    return dict(id=sid, category=category, group_id=group or sid, source=dataset,
                split=split, gold=label > 0, micro=label == 1)


def fixture():
    arm_ids = ("ST", "AN", "DY", "D1_neighbors_1", "PatchCore224")
    cal = []
    test = []
    cal_scores = []
    test_scores = []
    for category in ("p", "q"):
        for j in range(20):
            cal.append(sample(f"c{category}{j:02}", "cal", category=category,
                              group=f"c{category}-mix{j//2}" if j < 4 else None))
            base = 0. if j >= 17 else -1.
            cal_scores.append([base, 2 + base, 2 + base, 3 + base, np.nan])
        y = [0, 0, 0, 0, 1, 1, 2, 2] if category == "p" else [0, 0, 0, 0]
        score = [
            [0, 2, 2, 3, np.nan], [1e-6, 1.5, 1.5, 3.0, np.nan],
            [0.9e-6, 2.5, 2.5, 3.2, np.nan], [-0.9e-6, 3.0, 3.0, 3.1, np.nan],
            [0, 2, 2, 3.0, np.nan], [1, 2.5, 2.5, 3.5, np.nan],
            [-1, 3.5, 3.5, 3.5, np.nan], [2, 4.0, 4.0, 4.0, np.nan],
        ]
        for j, label in enumerate(y):
            test.append(sample(f"t{category}{j}", "test", label, category=category,
                               group=f"t{category}-mix" if j in (0, 4) else None))
            test_scores.append(score[j])
    return cal, np.array(cal_scores), test, np.array(test_scores), arm_ids


def lookup(rows, **fields):
    match = [row for row in rows if all(row[key] == value for key, value in fields.items())]
    if len(match) != 1:
        raise AssertionError((fields, match))
    return match[0]


def oracle(cal, test, labels, cal_weights, test_weights):
    """Direct literal replication and pair enumeration for one bootstrap row."""
    expanded_cal = [score for score, w in zip(cal, cal_weights) for _ in range(w)]
    cutoff = sorted(expanded_cal)[(95 * len(expanded_cal) - 1) // 100]
    expanded_test = [(score, label) for score, label, w in zip(test, labels, test_weights)
                     for _ in range(w)]
    positive = [s for s, label in expanded_test if label]
    normal = [s for s, label in expanded_test if not label]
    micro = [s for s, label in expanded_test if label == 1]
    normal_cut = sorted(normal)[(95 * len(normal) - 1) // 100]
    alpha = (Fraction(len(normal), 20) - sum(s > normal_cut for s in normal)) / normal.count(normal_cut)
    precision_recall = defaultdict(list)
    for score, y in expanded_test:
        precision_recall[score].append(y)
    seen = tp = 0
    ap = Fraction(0)
    for _, ys in sorted(precision_recall.items(), reverse=True):
        seen += len(ys)
        pos = sum(y > 0 for y in ys)
        tp += pos
        ap += Fraction(pos * tp, len(positive) * seen)
    auc = mean((float(p > n) + .5 * float(p == n)) for p in positive for n in normal)
    strict = [sum(s > cutoff for s in subset) for subset in (micro, normal, positive)]
    expected = [sum(Fraction(int(s > normal_cut)) + alpha * int(s == normal_cut)
                    for s in subset) for subset in (micro, positive)]
    return cutoff, strict + [float(v) for v in expected], auc, float(ap)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.cal, self.ca, self.test, self.te, self.arms = fixture()
        self.missing = {"PatchCore224": "synthetic unavailable"}

    def test_quantile_independent_export_and_reordered_scores(self):
        cal = calibrate("VisA", self.cal, self.ca, arm_ids=self.arms, missing=self.missing)
        self.assertEqual(cal.cuts["p"], {"ST": 0, "AN": 2, "DY": 2, "D1_neighbors_1": 3})
        self.assertEqual(lookup(cal.rows, category="p", arm="ST")["ties"], 3)
        self.assertEqual(lookup(cal.rows, category="p", arm="ST")["false_positives"], 0)
        self.assertEqual(lookup(cal.rows, category="p", arm="ST")["rank"], 19)
        self.assertEqual(lookup(cal.rows, category="p", arm="PatchCore224")["status"], "missing")
        reverse = calibrate("VisA", {r["id"]: r for r in self.cal[::-1]}, self.ca[::-1],
                            arm_ids=self.arms, missing=self.missing)
        self.assertEqual(cal.digest, reverse.digest)
        scratch = Path(__file__).resolve().parents[5] / ".tmp/e006/stats"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            artifact = Path(folder) / "cuts.json"
            csv_file = Path(folder) / "thresholds.csv"
            self.assertEqual(write_calibration(artifact, cal), cal.digest)
            self.assertEqual(read_calibration(artifact), cal)
            self.assertEqual(write_calibration(artifact, cal), cal.digest)
            write_thresholds(csv_file, cal)
            with csv_file.open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 10)
            modified = json.loads(artifact.read_bytes())
            modified["cuts"]["p"]["ST"] += 1e-6
            artifact.write_text(json.dumps(modified))
            with self.assertRaises(FileExistsError):
                write_calibration(artifact, cal)
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                read_calibration(artifact)

    def test_reject_calibration_split_score_and_pairing_drift(self):
        options = dict(arm_ids=self.arms, missing=self.missing)
        cal = calibrate("VisA", self.cal, self.ca, **options)
        altered = self.ca.copy()
        altered[0, 0] += .5
        with self.assertRaisesRegex(ValueError, "thresholds changed"):
            analyze(cal, self.cal, altered, self.test, self.te, reps=0)
        with self.assertRaisesRegex(ValueError, "calibration must be normal"):
            calibrate("VisA", [dict(self.cal[0], gold=1)] + self.cal[1:], self.ca, **options)
        with self.assertRaisesRegex(ValueError, "wrong dataset or split"):
            calibrate("VisA", [dict(self.cal[0], split="test")] + self.cal[1:], self.ca, **options)
        with self.assertRaisesRegex(ValueError, "duplicate sample"):
            calibrate("VisA", [self.cal[1]] + self.cal[1:], self.ca, **options)
        with self.assertRaisesRegex(ValueError, "share an ID or group"):
            analyze(cal, self.cal, self.ca, [dict(self.test[0], group_id=self.cal[0]["group_id"])]
                    + self.test[1:], self.te, reps=0)
        with self.assertRaisesRegex(ValueError, "numpy.float64"):
            calibrate("VisA", self.cal, self.ca.astype(np.float32), **options)
        with self.assertRaisesRegex(ValueError, "all NaN"):
            calibrate("VisA", self.cal, np.nan_to_num(self.ca), **options)
        with self.assertRaisesRegex(ValueError, "nonfinite or incomplete"):
            calibrate("VisA", self.cal, self.ca, arm_ids=self.arms)

    def test_test_only_absence_preserves_frozen_thresholds(self):
        frozen = calibrate("VisA", self.cal, self.ca, arm_ids=self.arms, missing=self.missing)
        scores = self.te.copy()
        scores[:, self.arms.index("AN")] = np.nan
        output = analyze(frozen, self.cal, self.ca, self.test, scores, reps=2,
                         test_missing={"AN": "test failed"})
        threshold = lookup(output["thresholds"], category="p", arm="AN")
        self.assertEqual((threshold["status"], threshold["cutoff"]), ("available", 2.))
        availability = lookup(output["availability"], arm="AN")
        self.assertEqual((availability["status"], availability["missing_phase"]), ("missing", "test"))
        gate = lookup(output["screening"], omitted="ALL", arm="D1_neighbors_1")
        self.assertEqual(gate["status"], "blocked")
        self.assertIn("AN: test failed", gate["reason"])

    def test_true_five_percent_and_ties(self):
        cal = [sample(str(i), "cal") for i in range(20)]
        scores = np.arange(20, dtype=np.float64)[:, None]
        result = calibrate("VisA", cal, scores, arm_ids=("ST",))
        self.assertEqual((result.rows[0]["cutoff"], result.rows[0]["false_positives"]), (18., 1))
        self.assertEqual(result.rows[0]["fpr"], .05)
        scores[-2] = 19.
        result = calibrate("VisA", cal, scores, arm_ids=("ST",))
        self.assertEqual((result.rows[0]["cutoff"], result.rows[0]["false_positives"]), (19., 0))


class PairedTests(unittest.TestCase):
    def test_mixed_groups_and_brute_force_weighted_metrics(self):
        group_ids = ["mix-a", "mix-a", "mix-b", "mix-b", "n", "m", "p"]
        labels = np.array([0, 1, 1, 0, 0, 1, 2])
        layout = groups_for(group_ids, labels)
        w_test = multiplicities(layout, np.random.default_rng(100), 35)
        np.testing.assert_array_equal(w_test[:, 0], w_test[:, 1])
        np.testing.assert_array_equal(w_test[:, 2], w_test[:, 3])
        np.testing.assert_array_equal(w_test[:, 0] + w_test[:, 2], 2)
        np.testing.assert_array_equal(w_test[:, 4:], 1)
        w_cal = multiplicities(groups_for(["a", "a", "b", "c"], [0, 0, 0, 0]),
                               np.random.default_rng(101), 35)
        cal = np.array([.3, .1, 2., .5])
        test = np.array([.2, .1, .2, .1, .5, .5, .3])
        xs = ArmOrder.from_scores(cal, test, labels)
        got = xs.estimates(w_cal, w_test, w_test[:, labels == 0].sum(axis=1),
                           w_test[:, labels > 0].sum(axis=1))
        expected = tuple(zip(*(oracle(cal, test, labels, wc, wt)
                               for wc, wt in zip(w_cal, w_test))))
        self.assertGreater(len(set(got[0])), 1)
        for value, reference in zip(got, expected):
            np.testing.assert_allclose(value, reference, rtol=0, atol=2e-15)

    def test_undefined_class_metrics_and_interpolation_endpoints(self):
        normals = np.arange(20, dtype=np.float64)
        cal = np.arange(30, dtype=np.float64)
        x = np.array([*normals, 18., 18.5, 19.])
        labels = np.array([0] * 20 + [1, 1, 2])
        wc = np.ones((1, len(cal)), dtype=np.int32)
        wt = np.ones((1, len(x)), dtype=np.int32)
        estimate = ArmOrder.from_scores(cal, x, labels).estimates(
            wc, wt, np.array([20]), np.array([3])
        )
        self.assertEqual((estimate[1][0, 3], estimate[1][0, 4]), (1., 2.))
        for label, expected_ap in ((0, np.nan), (1, 1.0)):
            y = np.full(len(x), label, dtype=np.int8)
            got = ArmOrder.from_scores(cal, x, y).estimates(
                wc, wt, np.array([(y == 0).sum()]), np.array([(y > 0).sum()])
            )
            np.testing.assert_equal(got[2], [np.nan])
            np.testing.assert_equal(got[3], [expected_ap])

    def test_complete_output_cross_block_and_reorder(self):
        cal, c, test, t, arms = fixture()
        frozen = calibrate("VisA", cal, c, arm_ids=arms, missing={"PatchCore224": "test"})
        result = analyze(frozen, cal, c, test, t, reps=140, all_pairs=True)
        again = analyze(frozen, cal[::-1], c[::-1], test[::-1], t[::-1], reps=140, all_pairs=True)
        self.assertEqual(result, again)
        product = lookup(result["quality"], category="q", arm="ST")
        self.assertIsNone(product["ap"])
        self.assertIsNone(product["auroc"])
        ap_interval = lookup(result["arm_intervals"], category="q", arm="ST", metric="ap")
        self.assertEqual(ap_interval["valid"], 0)
        overall = lookup(result["quality"], category="ALL", arm="ST")
        local = lookup(result["quality"], category="p", arm="ST")
        self.assertEqual(overall["ap_products"], 1)
        self.assertEqual(overall["ap"], local["ap"])
        self.assertEqual(overall["normal"], 8)
        self.assertEqual(overall["fpr"], .5)
        self.assertEqual(overall["micro_tp"], 1)
        pair = lookup(result["paired_intervals"], left="DY", right="AN")
        for field in ("auroc", "ap", "micro_recall", "recall_at_05", "fpr"):
            self.assertEqual([pair[f"{field}_{v}"] for v in ("delta", "low", "high")], [0., 0., 0.])
            self.assertEqual(pair[f"{field}_valid"], 140)
        transfer = lookup(result["transitions"], left="DY", right="ST", subset="normal")
        self.assertEqual(transfer["rescued"] - transfer["lost"], -transfer["alarm_delta"])
        near = lookup(result["threshold_sensitivity"], category="p", phase="test", arm="ST",
                      subset="normal")
        self.assertEqual((near["ties"], near["within_above"], near["within_below"]), (1, 1, 1))
        self.assertEqual((near["alarms_lower"], near["alarms_exact"], near["alarms_upper"]), (4, 2, 0))
        self.assertEqual(lookup(result["leave_one_product"], omitted="q", arm="ST")["auroc"],
                         local["auroc"])
        empty_micro = lookup(result["screening"], omitted="p", arm="D1_neighbors_1")
        self.assertEqual(empty_micro["reason"], "empty micro or normal denominator")
        interpolated = lookup(result["interpolation"], category="ALL", arm="ST")
        self.assertAlmostEqual(interpolated["expected_fp"], .4)
        self.assertAlmostEqual(interpolated["micro_at_05"], overall["micro_at_05"])
        self.assertEqual(lookup(result["availability"], arm="PatchCore224")["reason"], "test")
        private = result["all_pair_intervals"]
        self.assertEqual(len(private), 10)
        self.assertEqual(lookup(private, left="PatchCore224", right="AN")["status"], "missing")
        scratch = Path(__file__).resolve().parents[5] / ".tmp/e006/stats"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            paths = write_tables(folder, result)
            self.assertEqual(len(paths), len(result))
            with paths["paired_intervals"].open() as stream:
                row = next(csv.DictReader(stream))
                self.assertEqual(row["auroc_valid"], "140")

    def test_gate_inclusive_boundaries_and_adjacency(self):
        arms = ("ST", "AN", "B1", "B2", "B3", "B5")
        metrics = dict(micro_tp=np.array([[20, 22, 23, 23, 21, 24]]),
                       fp=np.array([[45, 45, 54, 54, 46, 55]]),
                       auroc=np.array([[.705, .705, .7, .7, .7, .705]]))
        rows = screening_rows("VisA", "ALL", metrics, arms, MATRIX, {})
        self.assertEqual([lookup(rows, arm=b)["status"] for b in arms[2:]],
                         ["pass", "pass", "st_only", "fail"])
        axis = lookup(list(stability_rows("VisA", rows, MATRIX)), axis="B_fixed")
        self.assertEqual(axis["members_in_order"], "ST|B1|B2|B3|B5|DY")
        self.assertEqual(axis["pass_pairs"], "B1+B2")
        blocked = screening_rows("VisA", "ALL", metrics, arms[:-1], MATRIX, {"B5": "failed"})
        self.assertEqual(lookup(blocked, arm="B5")["status"], "blocked")
        self.assertEqual(screening_rows("MVTec", "ALL", metrics, arms, MATRIX, {}), [])

    def test_comparison_inventory(self):
        pairs = set(comparisons(MATRIX, INDUSTRIAL, ARM_IDS, {"D1_neighbors_3"}))
        self.assertEqual(len(ARM_IDS), 64)
        for baseline in ("ST", "AN", "V", "D", "AP192", "PC_MAP_5", "ADORE_RANK", "PatchCore224"):
            self.assertIn(("D1_neighbors_1", baseline), pairs)
            self.assertIn(("D1_neighbors_3", baseline), pairs)
        self.assertIn(("A2_block_16", "AN16"), pairs)
        self.assertIn(("B_progress_power_mean025_0p5", "B4"), pairs)
        self.assertIn(("B_local_count_scale_6", "B5"), pairs)
        self.assertIn(("PC_MAP_1", "PatchCore224"), pairs)
        self.assertIn(("DINO192", "AnomalyDINO672"), pairs)


if __name__ == "__main__":
    unittest.main()
