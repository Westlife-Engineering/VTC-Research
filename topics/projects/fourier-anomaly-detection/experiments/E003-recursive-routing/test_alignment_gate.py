"""G78 synthetic CPU checks. No run registry or physical model calls."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

import alignment_gate as a
from test_two_peak import fixture, sample


def witnesses(value):
    d = np.full((4, 576), value, dtype=np.float32)
    item = sample()
    cut = 4.
    original, binary, trajectories, cuts, affine = fixture(item, d, cut, False)
    fits = a.tp.learn(np.random.default_rng(9).random((12, 4, 576), dtype=np.float32))
    fits["all"]["cut"] = cut
    old = {r["arm"]: r for r in a.tp.derive(item, d, fits, original, binary, trajectories, cuts, affine)}
    return item, d, original, binary, affine, old, cut


class TestAlignmentGate(unittest.TestCase):
    def test_witness_and_isolation(self):
        for number in (0., 2.):
            args = witnesses(number)
            _, d, original, _, _, _, _ = args
            self.assertEqual(a.validate(*args), bool(number))
            geometry = a.evaluate(d, oracle=True)
            # All shifts tie for flat fields. Even when G64 takes LF, all G78 arms take UB.
            rows = list(a.derive(geometry, original, a.g.sha_array(d)))
            self.assertEqual([x["arm"] for x in rows], a.ARMS)
            for row in rows:
                self.assertEqual(row["branch"], "H")
                self.assertEqual(row["action"], a.bi.HIGH)
                self.assertTrue(all(row[k] == original[a.bi.HIGH][k] for k in a.bi.SOURCE))
                self.assertEqual(row["signals"]["n_best"], 576)
                json.dumps(row, allow_nan=False)
            for index, arm, key in ((2, a.bi.LOW, "ids_hash"), (3, "b6_p_bin", "maps_sha"),
                                    (4, "r60_uen", "signals"), (5, "r64_all_ub", "position_hash")):
                copy = deepcopy(args)
                copy[index][arm][key] = "corrupt"
                with self.subTest(arm=arm), self.assertRaises(ValueError):
                    a.validate(*copy)

    def test_misaligned_and_blind(self):
        item, _, original, *_ = witnesses(0.)
        d = np.zeros((4, 576), np.float32)
        # Two real high cells in X. Both versions of Y need the blind shift.
        d[0, :2] = 1.
        d[2, 288:290] = 1.
        result = a.evaluate(d, oracle=True)
        rows = list(a.derive(result, original, a.g.sha_array(d)))
        self.assertEqual(len(rows), 8)
        for row in rows:
            self.assertEqual(row["branch"], "L")
            self.assertEqual(row["action"], a.bi.LOW)
            self.assertTrue(all(row[k] == original[a.bi.LOW][k] for k in a.bi.SOURCE))
            self.assertTrue(row["signals"]["blind_"+row["rule"]])
        diagnostics = a.Diagnostics()
        diagnostics.observe(item, result, True, True)
        activation = list(diagnostics.dispatch())
        self.assertEqual(len(activation), 16)
        self.assertTrue(all(r["n"] == r["blind_high"] == r["down_from_uen"] == 1 and not r["high"]
                            for r in activation))
        self.assertEqual({r["product"] for r in activation}, {"*", item["product"]})
        records = list(diagnostics.geometry())
        self.assertEqual(len(records), 4)
        self.assertTrue(all(x["gap"] < 0 and x["mean_gap"] == x["gap"] for x in records))
        corrupt = deepcopy(result)
        corrupt["late"]["f0"] += 1.
        with patch.object(a.core, "evaluate_all", return_value=corrupt), self.assertRaises(ValueError):
            a.evaluate(d)

    def test_support_has_no_output_arm(self):
        d = np.random.default_rng(35).random((4, 576), dtype=np.float32)
        result = a.evaluate(d)
        diagnostics = a.Diagnostics()
        for role in a.TOTAL:
            rec = dict(sample(2), role=role)
            diagnostics.observe(rec, result, True, True)
        self.assertEqual(set(diagnostics.counts), set(a.TOTAL))
        self.assertEqual({r["size"] for r in diagnostics.dispatch()}, {"support", "normal", "calibration"})
        self.assertEqual(a.config()["arms"], list(a.SPECS))
        self.assertEqual(len(a.ARMS), 8)
        self.assertNotIn("fits.json", a.FILES)
        with self.assertRaises(TypeError):
            a.evaluate(d, cut=1.)

    def test_query_alignment(self):
        items = {"aa": {}, "bb": {}}
        streams = {k: [(sid, k) for sid in items] for k in a.PRED}
        with patch.object(a.tp.ld, "stream", side_effect=lambda spec, ids: iter(spec)):
            self.assertEqual([r for _, r in a.aligned(items, streams)], [a.PRED, a.PRED])
            streams["G64"].reverse()
            with self.assertRaises(ValueError):
                list(a.aligned(items, streams))


if __name__ == "__main__":
    unittest.main()
