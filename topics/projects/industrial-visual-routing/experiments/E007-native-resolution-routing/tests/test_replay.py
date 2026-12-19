"""Replay on synthetic answers: how a 192-step quantity is carried to another budget, which
endpoint every branch of a route takes, and the calibration rule behind every count."""
from __future__ import annotations

import unittest

import numpy as np

from e007 import replay
from e007.common import ARMS, ENDPOINTS
from e007.replay import ROUTES, SIGNALS, CENTER, Split

LR, FO, FR, FO2, B3 = 0, 1, 2, 3, 4  # branch codes of X_RO_2_LR, X_RO_2_FO, X_OO_8_FR, X_OO_8_FO, A5_side_3
NAME = {LR: "X_RO_2_LR", FO: "X_RO_2_FO", FR: "X_OO_8_FR", FO2: "X_OO_8_FO", B3: "A5_side_3", 5: "A5_side_5"}
G1 = 0.5 * (0.4331963421505856 + 0.43320692891178414)  # P58_95916 low gate: midpoint of the archived E006 interval
G2 = 0.5 * (0.4340168534038154 + 0.43402740099836734)  # P58_15776 low gate


def BELOW(value):  # the next value under a gate
    return np.nextafter(value, 0.0)


def image(z, cp, ms=0.0, x=0, *, keep=192, cells=576, wide=None, plain=None):
    """One image with risk z (PKB0131 and TM0190 alike), concentration cp, MS0297 value and a
    divergence prefix that equals x at every one of the first ``keep`` picks."""
    sig = np.zeros((1, len(SIGNALS)))
    for column in (SIGNALS.index("pkb"), SIGNALS.index("tm")):
        sig[0, column] = z
        sig[0, column + 3] = z if wide is None else wide
    sig[0, SIGNALS.index("ms")] = sig[0, SIGNALS.index("ms_w")] = ms
    sig[0, SIGNALS.index("cp31")] = cp
    sig[0, SIGNALS.index("cp31_plain")] = cp if plain is None else plain
    return Split(np.array(["p/000"]), np.array(["p"]), np.array([1]), np.array([True]), np.zeros((1, len(ARMS))),
                 sig, [np.full(keep, x, dtype=np.int64)], np.array([cells]), np.array([keep]))


def decided(split, name, variant="default"):
    return NAME[int(replay.route(split, ROUTES[name], variant)[0])]


class Routes(unittest.TestCase):
    def test_p61_160510_low_side_reads_ms0297_and_the_upper_side_compares_the_two_orders(self):
        name = "P61_160510"
        self.assertEqual(decided(image(1.0, 0.0, ms=0.75), name), "X_RO_2_FO")
        self.assertEqual(decided(image(1.0, 0.0, ms=BELOW(0.75)), name), "X_RO_2_LR")
        self.assertEqual(decided(image(1.254, 1.0), name), "X_RO_2_LR")
        self.assertEqual(decided(image(1.255, 1.0), name), "X_OO_8_FR")  # the risk gate is a strict <
        self.assertEqual(decided(image(1.5, CENTER, x=4), name), "X_OO_8_FO")
        self.assertEqual(decided(image(1.5, CENTER, x=3), name), "X_OO_8_FR")
        self.assertEqual(decided(image(1.5, BELOW(CENTER), x=9), name), "A5_side_3")

    def test_the_other_six_routes(self):
        self.assertEqual(decided(image(1.258, 0.0), "P61_160690"), "X_RO_2_LR")  # t = 1.26, not 1.255
        self.assertEqual(decided(image(1.26, 1.0, x=9), "P61_160690"), "X_OO_8_FO")
        self.assertEqual(decided(image(1.239, 0.0), "P61_36096"), "X_RO_2_LR")  # t = 1.24
        self.assertEqual(decided(image(1.249, 1.0, x=0), "P61_36096"), "X_OO_8_FO")
        for z in (1.0, 1.254):
            self.assertEqual(decided(image(z, 0.0, ms=0.9), "P61_36231"), "X_RO_2_LR")  # the low side is fixed
        self.assertEqual(decided(image(1.5, CENTER, x=0), "P61_36231"), "X_OO_8_FO")  # x(41) < 1
        self.assertEqual(decided(image(1.5, CENTER, x=1), "P61_36231"), "X_OO_8_FR")
        self.assertEqual(decided(image(1.5, 0.0, x=1), "P61_36231"), "A5_side_3")
        self.assertEqual(decided(image(1.0, G1), "P58_95916"), "X_RO_2_LR")  # the low gate is a >= on CP31
        self.assertEqual(decided(image(1.0, BELOW(G1)), "P58_95916"), "X_RO_2_FO")
        self.assertEqual(decided(image(1.32, 1.0, x=4), "P58_95916"), "X_OO_8_FO")  # x(180) >= 4
        self.assertEqual(decided(image(1.32, 1.0, x=3), "P58_95916"), "X_OO_8_FR")
        self.assertEqual(decided(image(1.0, G2), "P58_15776"), "X_RO_2_LR")
        self.assertEqual(decided(image(1.0, BELOW(G2)), "P58_15776"), "X_RO_2_FO")
        self.assertEqual(decided(image(1.5, CENTER, x=9), "P58_15776"), "X_OO_8_FR")  # never compares the orders
        self.assertEqual(decided(image(1.5, 0.0, x=9), "P58_15776"), "A5_side_3")
        self.assertEqual(decided(image(1.0, CENTER), "P53_72463"), "X_RO_2_LR")
        self.assertEqual(decided(image(1.0, BELOW(CENTER)), "P53_72463"), "X_RO_2_FO")
        self.assertEqual(decided(image(1.32, CENTER, x=9), "P53_72463"), "X_OO_8_FR")
        self.assertEqual(decided(image(1.32, 0.0, x=9), "P53_72463"), "A5_side_3")

    def test_p61_reads_pkb0131_and_p58_p53_read_tm0190(self):
        split = image(1.0, CENTER)
        split.sig[0, SIGNALS.index("pkb")] = 1.5
        self.assertEqual(decided(split, "P53_72463"), "X_RO_2_LR")
        self.assertEqual(decided(split, "P61_36231"), "X_OO_8_FO")

    def test_positions_move_with_the_budget_unless_carried_plain(self):
        self.assertEqual(decided(image(1.5, CENTER, x=13, keep=624), "P61_160510"), "X_OO_8_FO")  # x(579) >= 13
        self.assertEqual(decided(image(1.5, CENTER, x=12, keep=624), "P61_160510"), "X_OO_8_FR")
        self.assertEqual(decided(image(1.5, CENTER, x=4, keep=624), "P61_160510", "prefix_plain"), "X_OO_8_FO")
        late = image(1.5, CENTER, x=0, keep=624)  # zero up to pick 578, 20 from pick 579 on
        late.div[0][578:] = 20
        self.assertEqual(decided(late, "P61_160510"), "X_OO_8_FO")
        early = image(1.5, CENTER, x=0, keep=624)  # 20 over picks 178 to 300 only
        early.div[0][177:300] = 20
        self.assertEqual(decided(early, "P61_160510"), "X_OO_8_FR")
        self.assertEqual(decided(early, "P61_160510", "prefix_plain"), "X_OO_8_FO")

    def test_variants_read_the_other_carried_columns(self):
        self.assertEqual(replay.VARIANTS["cp_plain"], ("scaled", "plain", "", "3"))
        self.assertEqual(replay.VARIANTS["wide_peaks"], ("scaled", "scaled", "_w", "3"))
        self.assertEqual(replay.VARIANTS["prefix_and_cp_plain"], ("plain", "plain", "", "3"))
        self.assertEqual(replay.VARIANTS["physical_a5"], ("scaled", "scaled", "", "physical"))
        split = image(1.5, 0.0, plain=CENTER, x=0)  # the scaled CP31 is low, the plain one is high
        self.assertEqual(decided(split, "P58_15776"), "A5_side_3")
        self.assertEqual(decided(split, "P58_15776", "cp_plain"), "X_OO_8_FR")
        split = image(1.0, CENTER, wide=1.5, x=0)  # the default risk is low, the wide-peak risk is high
        self.assertEqual(decided(split, "P61_160510"), "X_RO_2_LR")
        self.assertEqual(decided(split, "P61_160510", "wide_peaks"), "X_OO_8_FR")

    def test_the_physical_window_grows_only_where_the_grid_did(self):
        self.assertEqual(replay.A5_PHYSICAL_CELLS, round(576 * 1.5 ** 2))
        for cells, window in ((576, "A5_side_3"), (1024, "A5_side_3"), (1295, "A5_side_3"), (1296, "A5_side_5"),
                              (1369, "A5_side_5"), (1872, "A5_side_5"), (1944, "A5_side_5")):
            background = image(1.5, 0.0, keep=cells // 3, cells=cells)
            self.assertEqual(decided(background, "P58_15776", "physical_a5"), window, cells)
            self.assertEqual(decided(background, "P58_15776"), "A5_side_3", cells)  # the default keeps the 3x3 window
        self.assertEqual(decided(image(1.0, CENTER, keep=624, cells=1872), "P53_72463", "physical_a5"), "X_RO_2_LR")


class Calibration(unittest.TestCase):
    def cohort(self, scores, labels):
        scores = np.asarray(scores, dtype=np.float64)
        n = len(labels)
        return Split(np.array([f"p/{i:03d}" for i in range(n)]), np.array(["p"] * n), np.array([v > 0 for v in labels]),
                     np.array([v == 1 for v in labels]), scores, np.zeros((n, len(SIGNALS))),
                     [np.zeros(192, dtype=np.int64) for _ in range(n)], np.full(n, 576), np.full(n, 192))

    def test_the_threshold_is_the_ceiling_of_095n_smallest_calibration_score_and_alarms_are_strict(self):
        for n in (20, 21, 40, 100):
            cal = self.cohort([[float(v)] for v in range(n)], [0] * n)
            test = self.cohort([[0.0], [0.0]], [0, 1])
            result, _ = replay.metrics(cal, test, np.zeros((2, 1), dtype=int), np.zeros((n, 1), dtype=int))
            rank = (95 * n + 99) // 100
            self.assertEqual(result["cuts"]["p"][0], float(rank - 1))
            self.assertEqual(n - rank, int((cal.scores[:, 0] > result["cuts"]["p"][0]).sum()))
            self.assertLessEqual(n - rank, n // 20)
        cal = self.cohort([[float(v)] for v in range(20)], [0] * 20)
        test = self.cohort([[18.0], [18.5], [17.0]], [0, 1, 1])
        result, _ = replay.metrics(cal, test, np.zeros((3, 1), dtype=int), np.zeros((20, 1), dtype=int))
        self.assertEqual((int(result["micro"][0]), int(result["fp"][0]), int(result["tp"][0])), (1, 0, 1))

    def test_counts_pool_over_products_and_rank_metrics_are_product_means(self):
        rng = np.random.default_rng(0)
        cal, test = self.cohort(rng.normal(size=(60, 1)), [0] * 60), self.cohort(rng.normal(size=(80, 1)), [i % 4 == 0 for i in range(80)])
        for split in (cal, test):
            split.cat = np.array(["a"] * (len(split.ids) // 2) + ["b"] * (len(split.ids) // 2))
            split.index = {c: np.flatnonzero(split.cat == c) for c in ("a", "b")}
            split.products = ["a", "b"]
        result, per_product = replay.metrics(cal, test, np.zeros((80, 1), dtype=int), np.zeros((60, 1), dtype=int))
        micro = sum(p["hit"][:, 0] & (test.label[test.index[p["product"]]] == 1) for p in per_product).sum()
        self.assertEqual(int(result["micro"][0]), int(micro))
        self.assertAlmostEqual(result["auroc"][0], sum(p["auroc"][0] for p in per_product) / 2, places=12)
        self.assertAlmostEqual(result["ap"][0], sum(p["ap"][0] for p in per_product) / 2, places=12)
        self.assertEqual((result["normal_n"], result["positive_n"], result["micro_n"]), (60, 20, 20))

    def test_routed_configurations_calibrate_on_their_own_calibration_columns(self):
        cal = self.cohort([[0.0, 5.0], [1.0, 6.0], [2.0, 7.0], [3.0, 8.0]], [0] * 4)
        test = self.cohort([[0.5, 5.5], [2.5, 7.5]], [0, 1])
        columns = np.concatenate([np.zeros((2, 1), dtype=int), np.ones((2, 1), dtype=int)], axis=1)  # arm 1 when routed
        cal_columns = np.array([[0, 1], [0, 0], [0, 1], [0, 0]])
        result, _ = replay.metrics(cal, test, columns, cal_columns)
        self.assertEqual(result["cuts"]["p"].tolist(), [3.0, 7.0])  # of (0, 1, 2, 3) and of (5, 1, 7, 3): the 4th of 4
        self.assertEqual((int(result["fp"][1]), int(result["tp"][1])), (0, 1))  # 5.5 stays under 7, 7.5 goes over

    def test_evaluate_lists_fixed_arms_then_routes_and_maps_branches_to_arm_indices(self):
        cal = self.cohort(np.zeros((10, len(ARMS))), [0] * 10)
        test = self.cohort(np.zeros((6, len(ARMS))), [0, 1] * 3)
        names, columns, _, _, actions, cal_columns = replay.evaluate(cal, test, ("default", "wide_peaks"))
        self.assertEqual(names[:len(ARMS)], list(ARMS))
        self.assertEqual(len(names), len(ARMS) + 2 * len(ROUTES))
        self.assertEqual((columns.shape, cal_columns.shape), ((6, len(names)), (10, len(names))))
        self.assertTrue(np.array_equal(columns[:, :len(ARMS)], np.tile(np.arange(len(ARMS)), (6, 1))))
        for key, action in actions.items():
            route_name, _, variant = key.partition("@")
            self.assertTrue(set(action.tolist()) <= {LR, FO, FR, FO2, B3}, key)
            self.assertEqual(replay.route(test, ROUTES[route_name], variant).tolist(), action.tolist())
        self.assertEqual([ARMS[c] for c in (LR, FO, FR, FO2, B3)],
                         ["X_RO_2_LR", "X_RO_2_FO", "X_OO_8_FR", "X_OO_8_FO", "A5_side_3"])
        self.assertEqual(sorted(set(ENDPOINTS) - {ARMS[c] for c in (LR, FO, FR, FO2, B3)}), ["A5_side_5", "AN", "AP192", "ST"])


if __name__ == "__main__":
    unittest.main()
