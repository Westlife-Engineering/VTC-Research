"""Tests of the E008 replay and tables that need neither a GPU nor the run tree.

    PYTHONPATH=. python -B -m unittest discover -s tests
"""
from __future__ import annotations

import csv
import unittest

import numpy as np

from e008.collect import ALL_ARMS, KIND, LIBRARY, METRICS, RESULTS, Positions, point, read
from e008.common import ROUTE_NAMES, ROUTES, budget, carried
from e008.sweep import cp_pair, prefix_x
from e007.replay import CENTER, SIGNALS, Split, route
from e007.signals import concentration_pair

PREFIX = (41, 178, 180)


def example(keep):
    """A divergence that is a known function of k, and what ``prefix_x`` stores of it."""
    div = np.array([min(k // 40, 5) for k in range(1, keep + 1)], dtype=np.int64)
    return {f"{key}@2": value for key, value in prefix_x(div, keep).items()}, div  # as the table stores it


class PositionsTest(unittest.TestCase):
    def test_reads_exactly_what_the_routes_read(self):
        for keep in (39, 52, 71, 114, 162, 208, 389, 648, 972):
            row, div = example(keep)
            at = Positions(row, 2, keep)
            self.assertEqual(len(at), keep)
            for p in PREFIX:
                self.assertEqual(at[int(carried(p, keep, "scaled")) - 1], div[int(carried(p, keep, "scaled")) - 1])
                self.assertEqual(at[min(p, keep) - 1], div[min(p, keep) - 1])

    def test_any_other_position_is_an_error(self):
        at = Positions(example(162)[0], 2, 162)
        known = set(at.values)
        for index in range(162):
            if index not in known:
                with self.assertRaises(KeyError):
                    at[index]


class BudgetTest(unittest.TestCase):
    def test_cp_follows_the_kept_rows_and_matches_e007_at_one_third(self):
        # Every product grid of the two datasets. Elsewhere the two roundings can differ by one cell.
        for n in (1932, 1944, 1920, 1900, 1904, 1872, 1886, 1024, 1369, 1296, 625, 841, 900):
            self.assertEqual(cp_pair(budget(n, 3)), concentration_pair(n, False), n)
        self.assertNotEqual(cp_pair(budget(197, 3)), concentration_pair(197, False))
        self.assertEqual(cp_pair(192), (48, 192))
        self.assertEqual(cp_pair(52), (13, 52))

    def test_kept_rows_of_the_extreme_products(self):
        self.assertEqual([budget(1944, d) for d in (2, 4, 5, 8, 12)], [972, 486, 389, 243, 162])
        self.assertEqual([budget(625, d) for d in (2, 4, 5, 8, 12)], [313, 156, 125, 78, 52])

    def test_carried_positions_and_swap_counts(self):
        # 1 and 4 both round to 1 once k <= 71: the swap gate of P61 degenerates there.
        self.assertEqual([carried(v, 52, "scaled") for v in (1, 4, 41, 178, 180)], [1, 1, 11, 48, 49])
        self.assertEqual([carried(v, 972, "scaled") for v in (1, 4, 41, 178, 180)], [5, 20, 208, 901, 911])
        self.assertEqual(carried(178, 114, "plain"), 114)


def split_for(keep, risk, concentration, follows):
    """Calibration-like rows: every image has one risk value and one CP31 value. ``sig`` carries
    the CP31 that follows the kept rows, ``sig_image`` the one E007 used."""
    n = len(concentration)
    sig = np.zeros((n, len(SIGNALS)))
    sig[:, SIGNALS.index("pkb")] = risk
    sig[:, SIGNALS.index("cp31")] = concentration if follows else 0.4
    rows = [example(int(k))[0] for k in np.asarray(keep)]
    split = Split(np.array([f"i{i}" for i in range(n)]), np.array(["p"] * n), np.zeros(n, bool), np.zeros(n, bool),
                  np.zeros((n, 6)), sig, [Positions(row, 2, int(k)) for row, k in zip(rows, keep)],
                  np.full(n, 1369), np.asarray(keep), group=[f"i{i}" for i in range(n)])
    split.sig_image = sig.copy()
    split.sig_image[:, SIGNALS.index("cp31")] = concentration
    return split


class RouteTest(unittest.TestCase):
    def test_p61_branches_and_the_two_cp_definitions(self):
        spec = ROUTES["P61_160510"]
        five = lambda value: np.full(5, value)  # noqa: E731
        keep = np.full(5, 114)
        high, low = five(spec["t"] + 1), five(spec["t"] - 1)
        concentrated, diffuse = five(CENTER + 0.01), five(CENTER - 0.01)
        self.assertTrue(np.all(np.isin(route(split_for(keep, high, concentrated, True), spec), (2, 3))), "high risk, concentrated: upper branch")
        self.assertTrue(np.all(route(split_for(keep, high, diffuse, True), spec) == 4), "high risk, diffuse: background A5")
        # E007's CP31 is below the gate for every image here, whatever the kept rows are.
        self.assertTrue(np.all(route(split_for(keep, high, concentrated, False), spec) == 4))
        self.assertTrue(np.all(route(split_for(keep, low, diffuse, True), spec) == 0), "low risk: X_RO_2_LR")

    def test_every_configuration_has_a_kind_and_a_library_label(self):
        self.assertEqual(set(KIND), set(LIBRARY))
        self.assertEqual(set(ALL_ARMS) | set(ROUTE_NAMES), set(KIND))


class SelectorTest(unittest.TestCase):
    def test_closest_regular_grid(self):
        from e008.baselines import uniform_grid
        self.assertEqual(len(np.unique(uniform_grid(36, 54, 972))), 972)
        self.assertEqual(len(uniform_grid(36, 54, 389)), 390)
        self.assertEqual(len(uniform_grid(25, 25, 52)), 52)
        self.assertLess(uniform_grid(37, 37, 114).max(), 37 * 37)


@unittest.skipUnless((RESULTS / "scores_VisA.csv").exists() and (RESULTS / "scores_MVTec.csv").exists(),
                     "results/scores_<dataset>.csv are written by python -m e008.collect")
class CommittedTablesTest(unittest.TestCase):
    def test_one_third_reproduces_e007_s_table(self):
        """At 1/3 the nine fixed selections and D give E007's readings cell for cell, on every image. E008
        adds arms there (the paper baselines, SETS elsewhere); a product left out of the tables makes
        the pooled readings differ from E007's, so they are compared only when none is."""
        e007 = RESULTS.parent.parent / "E007-native-resolution-routing/results"
        with (e007 / "table2_native_internal.csv").open(newline="", encoding="utf-8") as fp:
            committed = {(r["dataset"], r["config"]): r for r in csv.DictReader(fp)}
        left = [r["dataset"] for r in owed_products_rows()] if (RESULTS / "scope.csv").exists() else []
        for ds in ("VisA", "MVTec"):
            entry = read(ds)[3]
            p = point(entry["cal"], entry["test"], entry["arms"])
            names = {name for d, name in committed if d == ds}
            self.assertTrue(names <= set(p["names"]), names - set(p["names"]))
            if ds in left:
                continue
            for j, name in enumerate(p["names"]):
                for metric in METRICS:
                    if name in names:
                        self.assertLess(abs(p["result"][metric][j] - float(committed[(ds, name)][metric])), 1e-12, (ds, name, metric))


def owed_products_rows():
    with (RESULTS / "scope.csv").open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


if __name__ == "__main__":
    unittest.main()
