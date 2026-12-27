"""D44 synthetic data only. No registered input or model imports required."""
from collections import Counter, defaultdict
import io
import unittest
from unittest.mock import patch

import numpy as np

import norm_shift as m
import paired as p
import residual_effects as r


def data(parent, actual, branch, sizes=None):
    return r.Batch(np.arange(len(parent)), np.array(sizes or ["calibration"]*len(parent)),
                   np.array(list(branch)), np.array(parent, float), np.array(actual, float),
                   np.equal(parent, actual), np.not_equal(parent, actual))


def example(cal):
    x = data([2, 0, 2, 0], [2, 2, 2, 2], "HLHL", ["tiny", "tiny", "normal", "normal"])
    tables = {t: [] for t in m.TABLES}
    parts = list(m.product({}, x, cal, np.ones((2, 4), int), np.ones((2, len(cal.size)), int), tables))
    rows = {(q["branch"], q["endpoint"], q["policy"]): q for q in m.effects({}, parts)}
    return tables["products"][0], rows


class TestNormShift(unittest.TestCase):
    def test_design(self):
        cfg = m.config()
        self.assertEqual(cfg["pred"], ["R19", "R27", "R36"])
        self.assertEqual(len({a for a, b in cfg["pairs"] if b == "c18_p_j"}), 9)

    def test_exact_translation_spills_to_unchanged_high(self):
        prod, rows = example(data([0]*20, [2]*12+[0]*8, "L"*12+"H"*8))
        self.assertEqual((prod["mu_point"], prod["excess_point"]), (2., 0.))
        hi = rows["H", "tiny_recall", "own"]
        self.assertEqual((hi["n"], hi["lost"], hi["shift_repeated_lost"]), (1, 1, 1))
        self.assertEqual(hi["centered_lost"], 0)
        self.assertEqual(hi["cut_on_actual_point"], -100.)
        self.assertEqual(rows["H", "tiny_recall", "fixed"]["actual_point"], 0.)
        self.assertEqual(rows["all", "tiny_recall", "own"]["other_net_point"], -50.)
        self.assertEqual(rows["L", "tiny_recall", "fixed"]["rescued"], 1)
        self.assertEqual(rows["H", "fpr", "own"]["shift_repeated_rescued"], 1)
        self.assertEqual(rows["L", "fpr", "fixed"]["lost"], 1)

    def test_zero_mean_wide_tail(self):
        cal = data([0]*20, [-4, 2, 2]+[0]*17, "L"*12+"H"*8)
        product, rows = example(cal)
        self.assertEqual(product["mu_point"], 0.)
        self.assertEqual(product["excess_point"], 2.)
        self.assertEqual(product["width_delta"], 2.)
        hi = rows["H", "tiny_recall", "own"]
        self.assertEqual((hi["lost"], hi["shift_repeated_lost"], hi["centered_repeated_lost"]), (1, 0, 1))

    def test_hold_out_group_and_empty_support(self):
        cal = data([0]*4, [2, 4, 8, 0], "LLLH")
        cal.groups[1] = 0
        weights = np.array([[1, 1, 1, 1], [2, 2, 1, 1], [3, 3, 0, 1]])
        mu, loo = r.fit(cal, "L", weights)
        np.testing.assert_allclose(mu, [14/3, 20/5, 3])
        np.testing.assert_allclose(loo, [[8, 8, 3], [8, 8, 3], [np.nan, np.nan, 3]])
        prod, rows = example(data([0]*3, [3, 0, 0], "LHH"))
        self.assertFalse(prod["identified"])
        self.assertIsNone(rows["H", "tiny_recall", "own"]["shift_point"])
        self.assertEqual(rows["H", "tiny_recall", "fixed"]["shift_point"], 0.)
        self.assertEqual(rows["H", "tiny_recall", "own"]["actual_valid"], 1)
        _, rows = example(data([0]*2, [0]*2, "HH"))
        self.assertIsNone(rows["L", "fpr", "fixed"]["centered_point"])
        self.assertEqual(rows["H", "fpr", "own"]["centered_point"], 0.)

    def test_second_family_keeps_full_validation(self):
        from pathlib import Path
        import json
        here = Path(__file__).resolve().parent/"configs"
        self.assertEqual(m.config(),json.loads((here/"D44.json").read_text()))
        self.assertEqual(list(m.series("D72")["R46"]),json.loads((here/"R46.json").read_text())["arms"])
        self.assertEqual(len(m.config("D72")["pairs"]),8)
        for k in m.series("D72")["R46"]:
            m.validate46(k, dict(distance_mode="joint",weight=None,schedule="off"), "H")
        for arm, args in [("r46_raw_only",("raw",0.,"off")), ("r46_raw_fixed",("raw",2.,"fixed")),
                          ("r46_no_both",("plain",2.,"off")), ("r46_no_cover",("mapped",2.,"off"))]:
            row = dict(zip(("distance_mode","weight","schedule"),args,strict=True))
            m.validate46(arm,row,"L")
            with self.assertRaises(ValueError):
                m.validate46(arm,dict(row,weight=1.),"L")
        with self.assertRaises(ValueError):
            m.config("unsupported")

    def test_registered_output_name_survives_table_loop(self):
        import json, tempfile
        from pathlib import Path
        from contextlib import redirect_stdout
        for name in ("D44", "D72a"):
            cfg = m.config(name)
            state = dict(name=name,config=cfg,config_hash="frozen",samples={},receipts={},parents=[])
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp)/"study.json"
                src.write_text(json.dumps(state))
                tables = {k:[dict(identified=True,product="test",dataset="synthetic")] for k in m.TABLES}
                logged = io.StringIO()
                with patch.object(m,"registry",return_value=({}, {}, {})), patch.object(m,"read"), \
                     patch.object(m,"analyze",return_value=tables), patch.object(m,"verify",return_value={}), \
                     redirect_stdout(logged):
                    m.main(src)
                audit = json.loads((src.parent/"out"/"audit.json").read_text())
                self.assertEqual(len(audit["outputs"]),4)
                self.assertTrue(logged.getvalue().startswith(name+" matched"))

    def test_diagonal_and_both_threshold_policies(self):
        a, b = "r27_zero", m.PARENT
        pred, obs, ids = {a: {}, b: {}}, {a: {}, b: {}}, {}
        for ds in ("d1", "d2"):
            for j in range(34):
                i = ds+"-"+str(j)
                role, branch = ("A" if j >= 24 else "calibration"), ("L" if j % 2 else "H")
                ids[i] = dict(id=i, group_id=ds+"-"+str(j if j != 3 else 1), role=role,
                              dataset=ds, product="test", label=int(j >= 28), tiny=j >= 30)
                for arm in (a, b):
                    change = int(arm == a and branch == "L")
                    score = float(j % 5 + change)
                    pred[arm][i] = score if role != "A" else (score, branch, 1, 1, 1+change)
                    obs[arm][i] = r.Reading(branch, (), b"order", 1+change, (score,))
        with patch.multiple(p, REPS=31, BASE=32), patch.object(m, "ARMS", {"R27": (a,)}):
            summary, details = p.quality(ids, pred, dict(arms=[a,b], pairs=[[a,b]]), io.StringIO())
            truth = {"R27": dict(summary=summary, cuts={p.product(q): q for q in details["products"]})}
            result = m.analyze(ids, obs, truth)
            flow = defaultdict(Counter)
            for row in result["flows"]:
                flow[row["dataset"], row["size"]].update({k: v for k, v in row.items() if type(v) is int})
            truth["R27"]["flow"] = [dict(values, dataset=ds, size=size, candidate=a, reference=b)
                                    for (ds, size), values in flow.items()]
            self.assertEqual(m.verify(result, truth)["paired_intervals"], 12)
            result["effects"][0]["actual_point"] = -999
            with self.assertRaises(ValueError):
                m.verify(result, truth)


if __name__ == "__main__":
    unittest.main()

