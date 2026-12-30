"""Synthetic CPU tests for N8/S6. No image, run directory or model required."""
from collections import defaultdict
from itertools import product
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_corner_stats as stats


def fixture(products=1, cameras=1):
    pairs, n6, base, ad, folds, rows = {}, {}, {}, {}, {}, []
    tags = ("28", "88", "full")
    for i, c, n in product(range(products), range(cameras), range(4)):
        label = f"product{i}"
        pid = f"{i}/{c}/{n}"
        pairs[pid] = dict(product=label, batch="expand_1", camera=f"C{c}",
                          visible=dict(view_id=pid+"v"), normal=dict(view_id=pid+"n"),
                          support=dict(R1="r1", R2="r2"))
        for s in stats.SUPPORTS:
            n6[s, pid] = dict(clear=int(n != 3), v_core_n=int(n == 0), n_core_n=0, v_g4_n=1, n_g4_n=1)
            scores = {k+t: (1., 0.) for t in tags for k in ("m", "f")}
            base[s, pid] = dict(product=label, code="QS" if n == 0 else "X",
                                bin="tiny" if n == 1 else "larger",
                                scores=dict(**scores, g16=(0., 0.), ad=(1., 0.)))
            ad[s, pid] = "No", "No"
            folds[s, label] = dict(
                cuts={k: 0 for k in base[s, pid]["scores"]},
                stats={"f"+t: dict(mean=[0, 0], sd=[1, 1]) for t in tags})
    cycle = stats.cycle(pairs)
    for i, s, a, role, cell in product(pairs, stats.SUPPORTS, stats.ROUTES, stats.ROLES, stats.CELLS):
        p = pairs[i]
        view = p[role]["view_id"]
        nxt, prev = cycle[i]
        donor = {"00": view, "V": nxt+"v", "N": nxt+"n", "P": prev+"n"}[cell]
        clear = n6[s, i]["clear"] * n6[s, nxt]["clear"]
        q, r = stats.SIZES[a]
        v = role == "visible"
        fresh = cell == "V" and a != "fixed28"
        delta = {"00": 0., "V": .25, "N": 0., "P": -.125}[cell]
        shift = int(cell != "00")
        rows.append(dict(pair_id=i, product=p["product"], batch=p["batch"], camera=p["camera"],
                         route=a, support=s, view_id=view, question_id=view+"::binary",
                         support_view_id=p["support"][s], role=role, cell=cell, donor=donor,
                         rows_query=q, rows_ref=r, overlap=q, clear=clear, changed=shift*64,
                         corner_n=64 if q == 576 else n6[s, i]["v_core_n"]*v,
                         g4_n="" if a == "ad" else 1+fresh, g16="" if a == "ad" else int(fresh),
                         m=int(v)+(1+v)*delta-2*(a == "full" and fresh),
                         h7_l2=shift, h7_cos=shift*.5, z_l2=shift*.1, z_cos=shift*.01, seam=2.,
                         pred="No", library="No", strict="", period="No", first_token=stats.NO,
                         library_token=stats.NO, changed_tie=0, yes=0, invalid=0, tie=0, answer_sha256="a"))
    return pairs, cycle, n6, base, ad, folds, rows


class CornerTests(unittest.TestCase):
    def test_cycle_alignment_and_rejections(self):
        pairs, cycle, n6, _, _, _, rows = fixture()
        self.assertEqual(cycle["0/0/0"], ("0/0/1", "0/0/3"))
        self.assertEqual(cycle["0/0/3"], ("0/0/0", "0/0/2"))
        data = stats.index(reversed(rows), pairs, cycle, n6)
        self.assertEqual(len(data), 320)
        for bad in (rows[:-1], rows+[rows[0]]):
            with self.assertRaises(ValueError):
                stats.index(bad, pairs, cycle, n6)
        target = data["R1", "fixed28", "0/0/0", "visible", "V"]
        for changes in (dict(g16=1), dict(g4_n=2), dict(overlap=11), dict(corner_n=0),
                        dict(donor="0/0/3n"), dict(clear=0), dict(support_view_id="r2"),
                        dict(yes=1), dict(z_l2=.25), dict(seam=float("nan"))):
            with self.subTest(changes=changes), patch.dict(target, changes), self.assertRaises(ValueError):
                stats.index(rows, pairs, cycle, n6)

    def test_frozen_geometry_and_original_drifts(self):
        pairs, cycle, n6, base, ad, folds, rows = fixture()
        data = stats.index(rows, pairs, cycle, n6)

        def signals(route):
            return stats.metrics(data, sorted(pairs), "R1", route, base, ad, folds)

        before, after = signals("fixed28"), signals("all28")
        np.testing.assert_array_equal(before["g16"], 0)
        np.testing.assert_array_equal(after["g16"][0, 0], [0, 1, 0, 0])
        np.testing.assert_array_equal(before["gate_f"][0, 1], [0, 1, 0, 0])
        np.testing.assert_array_equal(after["f"][0, 1], [0, 1.25, 0, -.125])
        self.assertNotIn("gate_f", signals("ad"))
        self.assertNotIn("g16", signals("ad"))
        data["R1", "all28", "0/0/1", "visible", "00"]["m"] = .1
        with self.assertRaisesRegex(ValueError, "00 drift"):
            signals("all28")
        ad["R1", "0/0/1"] = "Yes", "No"
        with self.assertRaisesRegex(ValueError, "AD 00"):
            signals("ad")

    def test_dose_ratio_and_seam_boundaries(self):
        h = np.array([[0, a, b, 9] for a, b in ((4, 5), (5, 4), (0, 0), (1, 0), (1, 2), (1, 1))])
        seam = np.array([[50, 2, 4, 80]]*len(h), float)
        seam[-1, 1] -= .001
        np.testing.assert_array_equal(stats.matched(h, seam), [1, 1, 0, 0, 0, 0])

    def test_equal_nonempty_camera_weights_and_cluster_intervals(self):
        # Camera means 1, 2 in product 0, and -3 in product 1. Product 2 is absent.
        group = np.array([0, 0, 0, 1, 2])
        camera = np.array([0, 0, 1, 0, 0])
        mask = group < 2
        draws = np.array([[1, 1, 1], [2, 1, 0], [1, 2, 0], [0, 0, 3]])
        groups = stats.weights(mask, group, camera, draws)
        matrix = np.zeros((5, 1, 4))
        matrix[:, 0, 1] = [0, 2, 2, -3, 999]
        matrix[:, 0, 3] = 1.
        tabs = defaultdict(list)
        stats.summarize(tabs, dict(role="normal", subset="clear"), ["m"], matrix, mask, groups, list("abc"))
        z = tabs["main"][0]
        self.assertEqual((z["n"], z["cameras"], z["products"], z["draws"]), (4, 3, 2, 2))
        self.assertEqual(z["insufficient"], 1)
        self.assertAlmostEqual(z["dV_N"], 0)
        self.assertAlmostEqual(z["dV_N_abs"], 2)
        self.assertAlmostEqual(z["dV_P"], -1)
        self.assertAlmostEqual(z["dP_N"], 1)
        self.assertEqual((z["dV_N_up"], z["dV_N_down"]), (2, 1))
        self.assertEqual((z["products_up"], z["products_down"]), (1, 1))
        self.assertEqual(tabs["product"][0]["dV_N"], 1.5)
        self.assertNotIn("dV_N", tabs["product"][2])
        np.testing.assert_allclose([z["dV_N_lo"], z["dV_N_hi"]], np.quantile([3/5, -3/4], [.025, .975]))
        empty = ~np.ones(5, bool)
        stats.summarize(tabs, {}, ["m"], matrix, empty, stats.weights(empty, group, camera, draws), list("abc"))
        self.assertEqual(tabs["main"][-1]["n"], 0)

    def test_actual_flips_include_invalid_and_tied_answers(self):
        pred = np.array([[0, 1, 0, 0], [0, 0, 1, 1], [0, 2, 1, 0], [0, 1, 2, 0]])
        values = dict(yes=(pred == 1).astype(int), invalid=(pred == 2).astype(int), tie=np.eye(4))
        tabs = defaultdict(list)
        stats.flips(tabs, {}, values, np.ones(4, bool))
        z = tabs["flips"][0]
        self.assertEqual(z["edge"], "V_N")
        self.assertEqual((z["changed"], z["changed_with_tie"]), (4, 2))
        self.assertEqual((z["no_to_yes"], z["yes_to_no"], z["yes_to_invalid"], z["invalid_to_yes"]),
                         (1, 1, 1, 1))

    def test_primary_contrasts_and_same_pair_intersection(self):
        pairs, cycle, n6, base, ad, folds, rows = fixture(18, 5)
        data = stats.index(rows, pairs, cycle, n6)
        with patch.object(stats, "DRAWS", 50):
            tabs = stats.aggregate(data, pairs, cycle, base, ad, folds)
        main = {(z["support"], z["route"], z["role"], z["subset"], z["metric"]): z for z in tabs["main"]}
        self.assertEqual(len(stats.primary(tabs["main"])), 14)
        self.assertEqual(len(tabs["cases"]), 1440)
        for role, n, expected in (("visible", 90, .5), ("normal", 180, .25), ("D", 90, .25), ("C", 90, .375)):
            row = main["R1", "fixed28", role, "no_corner", "m"]
            self.assertEqual(row["n"], n)
            self.assertAlmostEqual(row["dV_N"], expected)
        diff = main["R2", "all28-full", "normal", "clear", "gate_f"]
        self.assertAlmostEqual(diff["dV_N"], 1.)
        self.assertAlmostEqual(diff["dV_N_lo"], 1.)
        self.assertEqual((diff["dV_N_up"], diff["dV_N_down"]), (180, 0))
        gate = next(z for z in tabs["flips"] if z["support"] == "R2" and z["role"] == "normal"
                    and z["subset"] == "clear" and z["edge"] == "V_N" and z["route"] == "all28")
        self.assertEqual((gate["gate_added"], gate["gate_removed"], gate["gate_net"]), (180, 0, 180))
        self.assertEqual((gate["gate_before"], gate["gate_after"], gate["changed"]), (0, 180, 0))
        self.assertEqual(main["R1", "all28", "normal", "tiny", "m"]["n"], 90)
        self.assertEqual(main["R1", "all28", "normal", "donor_no_qs", "m"]["n"], 180)
        self.assertEqual(main["R1", "all28", "normal", "no_qs", "m"]["n"], 90)


if __name__ == "__main__":
    unittest.main()
