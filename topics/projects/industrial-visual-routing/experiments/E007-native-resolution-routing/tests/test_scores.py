"""The native half of the results is replayed from the committed per-image scores alone. With the
run tree gone, every count, threshold, branch allocation and product reading of the CSV tables
must come back from results/scores_<dataset>.csv and the routing code."""
from __future__ import annotations

import csv
import unittest

import numpy as np

from e007 import replay
from e007.common import DATASETS, EXP
from e007.data import budget
from e007.replay import ROUTES, VARIANTS_USED

RESULTS = EXP / "results"


def table(name):
    with (RESULTS / f"{name}.csv").open(newline="", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def counts(alarm, label):
    """Micro hits, false alarms and hits on any defect."""
    return int((alarm & (label == 1)).sum()), int((alarm & (label == 0)).sum()), int((alarm & (label > 0)).sum())


class FromScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not all((RESULTS / f"scores_{ds}.csv").exists() for ds in DATASETS):
            raise unittest.SkipTest("no per-image scores in results/")
        cls.splits = {ds: replay.load_scores(ds, RESULTS) for ds in DATASETS}
        cls.evaluation = {ds: replay.evaluate(s["cal"], s["test"], VARIANTS_USED) for ds, s in cls.splits.items()}

    def test_the_committed_scores_regenerate_themselves(self):
        for ds in DATASETS:
            again = replay.per_image_rows(ds, self.splits[ds])
            with (RESULTS / f"scores_{ds}.csv").open(newline="", encoding="utf-8") as fp:
                reader = csv.DictReader(fp)
                fields, committed = reader.fieldnames, list(reader)
            self.assertGreater(len(committed), 0)
            self.assertEqual([r["id"] for r in again], [r["id"] for r in committed])
            for new, old in zip(again, committed):
                for field in fields:
                    self.assertEqual(str(new[field]), old[field], (ds, new["id"], field))

    def test_every_native_table_is_reproduced(self):
        for ds in DATASETS:
            cal, test = self.splits[ds]["cal"], self.splits[ds]["test"]
            names, columns, result, per_product, actions, cal_columns = self.evaluation[ds]
            mine = lambda name: [r for r in table(name) if r["dataset"] == ds]
            second = {r["config"]: r for r in mine("table2_native_internal")}
            first = {r["config"]: r for r in mine("table1_same_config")}
            variants = {(r["route"], r["variant"]): r for r in mine("table2_mapping_variants")}
            products = {(r["product"], r["config"]): r for r in mine("products")}
            cuts = {(r["product"], r["config"]): r for r in mine("thresholds")}
            branches = {(r["route"], r["variant"], r["branch"]): r
                        for r in mine("branches") if r["resolution"] == "native"}
            for j, name in enumerate(names):
                route_name, _, variant = name.partition("@")
                target = variants[route_name, variant] if variant else second[name]
                self.assertEqual((int(target["micro"]), int(target["fp"]), int(target["tp"])),
                                 (int(result["micro"][j]), int(result["fp"][j]), int(result["tp"][j])), (ds, name))
                for metric in ("auroc", "ap"):
                    self.assertAlmostEqual(float(target[metric]), float(result[metric][j]), places=12, msg=(ds, name))
                if not variant:
                    for metric in ("micro", "fp", "tp", "auroc", "ap"):
                        self.assertAlmostEqual(float(first[name][f"native_{metric}"]), float(result[metric][j]), places=12)
                for reading in per_product:
                    ti, ci = test.index[reading["product"]], cal.index[reading["product"]]
                    got = products[reading["product"], name]
                    self.assertEqual((int(got["micro"]), int(got["fp"]), int(got["tp"])),
                                     counts(reading["hit"][:, j], test.label[ti]), (ds, name, reading["product"]))
                    self.assertAlmostEqual(float(got["auroc"]), float(reading["auroc"][j]), places=12)
                    self.assertAlmostEqual(float(got["ap"]), float(reading["ap"][j]), places=12)
                    got = cuts[reading["product"], name]
                    self.assertEqual(float(got["threshold"]), float(result["cuts"][reading["product"]][j]))
                    self.assertEqual(int(got["calibration_alarms"]),
                                     int((cal.scores[ci, cal_columns[ci, j]] > result["cuts"][reading["product"]][j]).sum()))
            for key, action in actions.items():
                route_name, _, variant = key.partition("@")
                j = names.index(key if variant != "default" else route_name)
                cal_action = replay.route(cal, ROUTES[route_name], variant)
                alarm = np.zeros(len(action), dtype=bool)
                for product in test.products:
                    ti = test.index[product]
                    alarm[ti] = test.scores[ti, columns[ti, j]] > result["cuts"][product][j]
                for code, branch in replay.BRANCH.items():
                    m = action == code
                    got = branches[route_name, variant, branch]
                    self.assertEqual((int(got["test_images"]), int(got["calibration_images"])),
                                     (int(m.sum()), int((cal_action == code).sum())), (ds, key, branch))
                    self.assertEqual((int(got["micro"]), int(got["fp"]), int(got["tp"])),
                                     counts(alarm & m, test.label), (ds, key, branch))

    def test_the_scores_hold_every_image_once_under_the_budget_rule(self):
        for ds in DATASETS:
            ids = [i for phase in ("cal", "test") for i in self.splits[ds][phase].ids.tolist()]
            self.assertEqual(len(ids), len(set(ids)))
            for phase in ("cal", "test"):
                split = self.splits[ds][phase]
                self.assertEqual(split.keep.tolist(), [budget(int(n)) for n in split.cells])
                if phase == "cal":
                    self.assertFalse(split.gold.any())
                else:
                    self.assertTrue(split.gold.any())


if __name__ == "__main__":
    unittest.main()
