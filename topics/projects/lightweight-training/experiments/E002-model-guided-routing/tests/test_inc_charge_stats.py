"""L10 CPU checks with a synthetic 90-camera design. No cohort access."""
import csv
from itertools import combinations
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_charge_design as design, inc_charge_stats as stats
from e002.config import NO, YES, digest
from e002.inc_account import table


def cohort():
    trials, blocks = {}, []
    for i, n in enumerate([2]*19 + [3]*57 + [4]*14):
        codes = ("A", "B", "QS", "Z")[:n]
        pairs = {c: (f"d{i}_{c}", f"r{i}_{c}") for c in codes}
        for _, r in pairs.values():
            trials[r] = [d for d, _ in pairs.values()]
        for a, b in combinations(codes, 2):
            da, ra = pairs[a]
            db, rb = pairs[b]
            blocks.append(dict(product=f"p{i//5}", camera=f"c{i%5}", a=a, b=b, da=da, db=db, ra=ra, rb=rb,
                no_qs="QS" not in (a, b), no_overlap=i < 30, area_reverse=i % 2 == 0,
                time_reverse=i < 10, strength_reverse=False))
    return trials, {}, blocks


def cases(index):
    for (r, d), (product, camera, code, donor_code) in index.items():
        for route, cells in stats.CELLS.items():
            for cell in cells:
                for role in ("visible", "normal"):
                    m = 1 if role == "visible" else -3
                    if route == "paired" and cell[1] == "1" and role == "visible":
                        m -= 2 + (code == donor_code)
                    token = YES if m > 0 else NO
                    flags = {k: int(k in stats.READINGS and m > 0) for k in stats.FLAGS}
                    yield dict(pair_id=r, donor_id=d, product=product, camera=camera, code=code, donor_code=donor_code,
                        bin="small", route=route, cell=cell, role=role, m=m, **flags,
                        g16="" if route in ("ad", "paired") else .125, first_token=token, library_token=token)


def save(root, rows):
    folder = root/"summary/charge"
    folder.mkdir(parents=True, exist_ok=True)
    table(folder/"cases.csv", rows)
    info = dict(source=str(root/"dataset"), manifest=design.MANIFEST, n=265,
                sha={"cases.csv": digest(folder/"cases.csv")})
    (folder/"audit.json").write_text(json.dumps(info))


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class Charge(unittest.TestCase):
    def test_full_synthetic_run_and_rejections(self):
        plan = cohort()
        index = stats.layout(plan[0], plan[2])
        rows = list(cases(index))
        self.assertEqual(len(rows), 19512)
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp, patch.object(design, "index", return_value=plan):
            root = Path(tmp)
            out = root/"summary/charge-stats"
            save(root, rows)
            (root/"summary/charge-design").mkdir()
            (root/"summary/charge-design/audit.json").write_text("{}")
            stats.run(root, out)
            info = json.loads((out/"audit.json").read_bytes())
            self.assertEqual(info["primary"], "cmp")
            self.assertEqual(info["sha"], {f.name: digest(f) for f in out.glob("*.csv")})
            self.assertEqual(len(read(out/"answers.csv")), 24)
            self.assertEqual(len(read(out/"product.csv")), 18)
            main = {(z["effect"], z["axis"]): z for z in read(out/"main.csv")
                    if z["route"] == "paired" and z["metric"] == "m"}
            expected = -2-(19/2+57/3+14/4)/90
            for axis, value in (("V", expected), ("N", 0), ("Dsc", expected), ("C", expected/2)):
                self.assertAlmostEqual(float(main["cmp", axis]["estimate"]), value)
                self.assertEqual(float(main["raw", axis]["estimate"]), 0)
            flip = next(z for z in read(out/"flips.csv") if z["source"] == z["target"] == "paired"
                        and z["start"] == "00" and z["end"] == "01" and z["axis"] == "V")
            self.assertEqual((flip["yes_up"], flip["yes_down"], flip["yes_net"]), ("0", "813", "-813"))
            blocks = {z["subset"]: z for z in read(out/"blocks.csv") if z["metric"] == "m"
                      and z["effect"] == "cmp_minus_raw"}
            self.assertAlmostEqual(float(blocks["all"]["estimate"]), -1)
            self.assertEqual(blocks["all"]["direction"], "-1")
            self.assertEqual(blocks["time_reverse"]["n"], "10")
            self.assertEqual(blocks["time_reverse"]["hi"], "")
            self.assertEqual(blocks["no_overlap"]["direction"], "")  # 30 cameras but 6 products
            self.assertEqual(blocks["strength_reverse"]["estimate"], "")
            decisions = {z["subset"]: z for z in read(out/"decision.csv")
                         if z["test"] == "association" and z["term"] == "cmp"}
            self.assertEqual(decisions["all"]["supported_direction"], "-1")
            self.assertEqual(decisions["time_reverse"]["supported_direction"], "")
            with self.assertRaisesRegex(ValueError, "destination"):
                stats.run(root, out)
            with (root/"summary/charge/cases.csv").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "provenance"):
                stats.load(root, index, design.MANIFEST)
            for bad in (rows[:-1], rows[:-1]+[rows[0]], [dict(rows[0], code="X")]+rows[1:]):
                save(root, bad)
                with self.assertRaisesRegex(ValueError, "case (key|coverage)"):
                    stats.load(root, index, design.MANIFEST)

    def test_layout_and_flags(self):
        trials, _, blocks = cohort()
        index = stats.layout(trials, blocks)
        with self.assertRaisesRegex(ValueError, "code block"):
            stats.layout(trials, blocks[:-1]+[blocks[0]])
        trials[next(iter(trials))].pop()
        with self.assertRaisesRegex(ValueError, "trial coverage"):
            stats.layout(trials, blocks)
        row = next(cases(index))
        stats.reading(dict(row, tie=1, changed_tie=1, library_token=NO, library=0))
        invalid = dict(row, tie=0, first_token=13, library_token=13, yes=0, invalid=1, library=0,
                       library_invalid=1, strict=0, strict_invalid=1, period=0, period_invalid=1)
        readout = stats.reading({k: str(v) for k, v in invalid.items()})
        self.assertEqual((readout["invalid"], readout["tie"], readout["first_token"]), (1, 0, 13))
        for edit in (dict(m="nan"), dict(yes=2), dict(invalid=1), dict(changed_tie=1)):
            with self.assertRaises(ValueError):
                stats.reading(dict(row, **edit))

    def test_each_primary_gate_is_strict(self):
        main = [dict(route="paired", axis="Dsc", effect=k, metric=metric, hi=-1., estimate=-1.)
                for k in ("total", "cmp", "raw", "cmp_E", "raw_E", "cmp_D", "raw_D",
                          "cmp_minus_half", "raw_minus_half") for metric in ("m", "yes")]
        secondary = [dict(subset=tag, route="paired", axis="Dsc", metric="m", effect=k, draws=4000,
                          n=80, cameras=40, products=10, direction=-1 if k == "cmp" else 0)
                     for tag in ("all", *stats.SUBSETS) for k in ("cmp", "raw", "cmp_minus_raw")]
        with self.assertRaisesRegex(ValueError, "contradictory"):
            stats.decision(main, secondary)
        def get(effect, metric):
            return next(z for z in main if z["effect"] == effect and z["metric"] == metric)
        get("cmp_minus_half", "m")["hi"] = 1.
        verdict = stats.decision(main, secondary)
        self.assertEqual([z["dominates"] for z in verdict[:2]], [0, 1])
        self.assertEqual(verdict[2]["supported_direction"], 0)  # term alone cannot decide
        for effect, metric, field in (("total", "m", "hi"), ("raw", "m", "hi"),
                                      ("raw_E", "m", "estimate"), ("raw_D", "m", "estimate"),
                                      ("raw", "yes", "estimate"), ("raw_minus_half", "m", "hi")):
            get(effect, metric)[field] = 0.
            self.assertEqual(stats.decision(main, secondary)[1]["dominates"], 0)
            get(effect, metric)[field] = -1.

    def test_zero_mean_keeps_zero_direction(self):
        labels = [(0, 0)]*4 + [(0, 1)]*9
        data = np.array([1.]*4 + [-1.]*9)
        result, _ = stats.aggregate(labels, data[:, None], np.ones(len(data), bool))
        self.assertEqual(result[0]["estimate"], 0.)

    def test_factorial(self):
        x = stats.effects({"00": 4., "01": 3., "10": 1., "11": -2.})
        self.assertEqual((x["cmp_E"], x["cmp_D"], x["raw_E"], x["raw_D"]), (-1, -3, -3, -5))
        self.assertEqual((x["total"], x["cmp"], x["raw"], x["interaction"]), (-6, -2, -4, -2))
        self.assertEqual((x["raw_minus_half"], x["cmp_minus_raw"]), (-1, 2))

    def test_hierarchical_mean_and_interval_cutoff(self):
        labels = [(j, c) for j in range(10) for c in range(3)] + [(0, 0), (0, 3)]
        x = np.zeros((len(labels), 1))
        x[-2] = 8
        summary, products = stats.aggregate(labels, x, np.ones(len(labels), bool))
        self.assertEqual(products[0]["estimates"][0], 1)
        self.assertAlmostEqual(summary[0]["estimate"], .1)
        for limit, draws in ((30, 4000), (29, 0)):
            result, _ = stats.aggregate(labels, x, np.arange(len(labels)) < limit)
            self.assertEqual(result[0]["draws"], draws)


if __name__ == "__main__":
    unittest.main()
