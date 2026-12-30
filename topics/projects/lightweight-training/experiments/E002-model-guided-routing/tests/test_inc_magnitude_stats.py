"""V4 synthetic cases. No access to a cohort, weights or GPU."""
from itertools import product
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_magnitude_stats as st


def cases(n=8):
    for i, m, s, g, a in product(range(n), st.MODELS, st.SUPPORTS, st.REGIONS, st.ARMS):
        j = i % 8
        sign = ((1, -1, -1, 1, 1, 1, -1, -1) if m == "qwen" else
                (-1, 1, -1, 1, -1, -1, 1, 1))[j]
        if m == "qwen" and s == "R2":
            sign *= -1
        nt = (1, 3, 12)[j % 3]
        row = dict(pair_id=str(i), product="AAABBCCD"[j] if n == 8 else "p"+str(i % 18),
                   camera="C2" if j == 2 else "C1", batch=str(i % 2),
                   bin="tiny" if j in (0, 2, 3) else "other", code="QS" if j in (3, 5) else "other",
                   n_t=nt, n_u=576-32*nt, model=m, support=s, region=g, arm=a, shard="synthetic")
        v, normal = (3, 2) if g == "t" else (2, 4)
        if a == "x":
            v, normal = 0, 0
        if a == "h" or (a == "f" and m == "ad" and i % 2 == 0):
            v, normal = (0, 4) if g == "t" else (6, 5)
        for role, score in (("V", v), ("N", normal)):
            base = math.exp(.4*sign) if (role, g) == ("V", "t") else 1.
            rate = {"x": 0., "r": 1., "h": math.exp(-.2), "b": 1.1, "f": math.exp(-.08), "d": 1.05}[a]
            dose = {"x": 100, "r": 0, "h": 4, "b": 4, "f": 1, "d": 1}[a]*(j+1)
            invalid = role == "N" and a == "x" and j == 0
            tie = role == "V" and a == "x" and j <= 1
            row[role.lower()] = score
            fields = dict(yes=int(score > 0), invalid=int(invalid), tie=int(tie),
                          changed_tie=int(tie and j == 0), A=base*rate, dose2=dose, origin="synthetic")
            row.update({role+"_"+k: val for k, val in fields.items()})
        yield row


def find(rows, **fields):
    hit, = [z for z in rows if all(z[k] == v for k, v in fields.items())]
    return hit


class MagnitudeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tabs = st.summarize(*st.index(reversed(list(cases()))), draws=100)
        cls.main = {(r["model"], r["support"], r["stratum"], r["contrast"], r["term"], r["metric"]): r
                    for r in cls.tabs["main"]}

    def cell(self, c, k="rank", m="ad", s="R1", subset="all", term="E"):
        return self.main[m, s, subset, c, term, k]

    def test_complete_configurations_and_orientation(self):
        def pair(c, i=0, m="qwen"):
            return find(self.tabs["examples"], pair_id=str(i), model=m, support="R1", contrast=c)
        self.assertEqual(len(self.main), len(self.tabs["main"]))
        orig = pair("r-x")
        self.assertEqual((orig["E_D"], orig["E_rank"], orig["E_yes_sep"]), (3, 1, 0))
        # Positive: (3,4) vs (0,2) on T and (6,4) vs (2,5) on P.
        # Score strict rank on each mixed configuration, before subtraction.
        a, b = pair("J"), pair("J", 1)
        self.assertEqual((a["T_D"], a["P_D"], a["E_D"], a["E_C"]), (1, 5, -4, 1))
        self.assertEqual((a["T_rank"], a["P_rank"], a["E_rank"], a["E_yes_sep"]), (0, 1, -1, 1))
        self.assertEqual((b["E_D"], b["E_rank"], b["E_yes_sep"]), (4, 1, -1))
        self.assertEqual((pair("double-x")["E_D"], pair("flat-x")["E_D"]), (-3, 1))
        self.assertEqual((pair("J_blind")["E_D"], pair("J_net")["E_rank"]), (0, -1))
        self.assertEqual(pair("J", m="ad")["E_D"], 4)
        self.assertEqual(pair("J-half")["E_D"], -5.5)
        self.assertEqual(pair("fixed_ad", m="ad")["E_rank"], 1)
        self.assertEqual(pair("fixed_qwen", m="ad")["E_rank"], -1)
        self.assertEqual(pair("fixed_plus", m="ad")["E_rank"], -1)
        self.assertEqual(pair("fixed_qwen", m="qwen")["E_rank"], 0)
        self.assertEqual(self.cell("J", m="qwen", subset="qwen_pos")["value"], -1)
        self.assertEqual(self.cell("J", m="qwen", subset="qwen_neg")["value"], 1)

    def test_paired_product_draws_and_full_cohort_centering(self):
        # Full-pool Qwen-centering weights are +1,-1,0,0,0,+1,-1,0.
        # The tiny subset (0,2,3) alone would have no sign variation within cameras.
        z = self.cell("center_qwen_net", subset="tiny")
        self.assertEqual((z["n"], z["products"], z["value"]), (3, 2, -1/3))
        self.assertEqual(self.cell("center_qwen", subset="qwen_constant")["n"], 4)
        self.assertEqual(self.cell("center_qwen", subset="qwen_constant")["value"], 0)
        self.assertEqual(self.cell("center_qwen", subset="qwen_mixed")["n"], 4)
        self.assertEqual(self.cell("center_qwen", subset="tiny", s="R2")["value"], 1/3)
        self.assertEqual(self.cell("center_qwen_net", subset="opposite")["n"], 6)
        weights = st.bootstrap(4, 100, 42)[1:]
        den = weights @ [2, 1, 0, 0]
        used = den > 0
        self.assertEqual(z["draws"], used.sum())
        np.testing.assert_allclose([z["lo"], z["hi"]],
                                   np.quantile(-weights[used, 0]/den[used], [.025, .975]))
        cross = self.cell("center_qwen_net", m="ad-qwen")
        draws = (weights @ [-1, 0, 1, 0])/(weights @ [3, 2, 2, 1])
        self.assertEqual(cross["value"], 0)
        np.testing.assert_allclose([cross["lo"], cross["hi"]], np.quantile(draws, [.025, .975]))
        self.assertEqual({k for m, *_, k in self.main if m == "ad-qwen"}, set(st.CROSS))
        # Paired bootstrap on J - half of the original effect.
        j = self.cell("J-half", k="D", m="qwen")
        diff = (weights @ [4, -8, 0, 4])/(weights @ [3, 2, 2, 1])-1.5
        np.testing.assert_allclose([j["lo"], j["hi"]], np.quantile(diff, [.025, .975]))

    def test_physical_counts_and_counterexamples(self):
        head = dict(model="qwen", support="R1", region="t", stratum="all")
        x = find(self.tabs["answers"], **head, arm="x")
        self.assertEqual((x["V_tie"], x["V_changed_tie"], x["N_invalid"], x["N_correct"],
                          x["V_repeat_x"], x["N_repeat_r"]), (2, 1, 1, 7, 8, 0))
        for c, k, gains, lost in (("r-x", "N_correct", 0, 7), ("r-x", "N_yes", 8, 0),
                                  ("h-r", "V_yes", 0, 8), ("double-flat", "V_yes", 4, 4)):
            z = find(self.tabs["changes"], **head, contrast=c, metric=k)
            self.assertEqual((z["added"], z["lost"]), (gains, lost))
        z = find(self.tabs["counter"], model="qwen", support="R1", contrast="J", metric="D")
        self.assertEqual((z["positive"], z["negative"], z["positive_to_negative"], z["worst"], z["best"]),
                         (4, 4, 4, "0", "1"))


    def test_realized_adaptive_and_fixed_doses(self):
        for z in self.tabs["geometry"]:
            self.assertEqual(z["passed"], 1)
            self.assertAlmostEqual(z["ratio"], 1)
            self.assertAlmostEqual(z["l2_ratio"], 1)
            self.assertAlmostEqual(z["actual"], 8*(.32 if z["mode"] == "fixed" else .8))
        for i, sign in (("0", 1), ("1", -1)):
            head = dict(model="qwen", support="R1", pair_id=i)
            z = find(self.tabs["doses"], mode="adaptive", **head)
            self.assertAlmostEqual(z["double_true"], sign*.8)
            self.assertAlmostEqual(z["flat_true"], 0)
            self.assertAlmostEqual(z["directed_true"], .8)
            self.assertAlmostEqual(z["ratio_true_VT"], math.exp(-.2))
            self.assertAlmostEqual(z["ratio_blind_NP"], 1.1)
            self.assertAlmostEqual(z["directed_blind"], -4*math.log(1.1))
            f = find(self.tabs["doses"], mode="fixed", **head)
            self.assertAlmostEqual(f["fixed_plus_true"], sign*.4+.16)
            self.assertAlmostEqual(f["fixed_minus_true"], sign*.4-.16)
        pairs, data = st.index(cases())
        ids = sorted(pairs)
        raw = st.arrays(ids, data, "ad", "R1")
        base = st.delta(raw["r"])
        tabs = {"geometry": [], "doses": []}

        def check():
            st.geometry(tabs, ids, pairs, "ad", "R1", raw, base, np.sign(base), False)
            return tabs["geometry"][-1]
        raw["b"][0, 0, 0, -1] += 64
        z = check()
        self.assertAlmostEqual(z["l2_ratio"], math.sqrt(640/576))
        self.assertEqual(z["passed"], 1)
        raw["b"][0, 0, 0, -1] += 64
        self.assertEqual(check()["dose_ok"], 0)
        raw["h"][0, 0, 0, -2] = 0
        z = check()
        self.assertEqual((z["undefined_true"], z["shift_ok"], z["positive_ok"], z["ratio"]), (1, 0, 0, None))
        raw["h"] = raw["b"] = raw["r"].copy()
        z = check()
        self.assertEqual((z["positive"], z["shift_ok"], z["dose_ok"], z["l2_ratio"]), (0, 0, 0, None))

    def test_sign_ties_carry_no_weight_and_mixed_group_is_preserved(self):
        x = np.array([1., 0., -1., 1., 1., -1.])
        g = np.array([0, 0, 0, 1, 1, 1])
        centered = st.center(x, g)
        np.testing.assert_allclose(centered, [1., 0., -1., 2/3, 2/3, -4/3])
        z = st.strata(range(6), [dict(bin="tiny", code="QS")]*6,
                      dict(ad=x, qwen=x), dict(qwen=centered), g)
        self.assertTrue(z["qwen_mixed"].all())
        self.assertEqual(z["qwen_tie"].sum(), 1)
        self.assertEqual(z["same"].sum(), 5)
        r = np.arange(6).reshape(-1, 1, 1, 1)
        hi, lo = st.orient(r, r+1, r-1, x)
        self.assertEqual(hi[1].item(), lo[1].item())
        np.testing.assert_array_equal((hi-lo).ravel(), 2*x)

    def test_joint_gates_reject_failure_on_second_support(self):
        rows = [dict(r, value=.02, lo=.001, hi=.05 if r["contrast"] != "J-half" else -.001)
                for r in self.tabs["main"] if r["stratum"] == "all"]
        geometry = [dict(r) for r in self.tabs["geometry"]]

        def status(name, metric="rank"):
            fields = dict(metric=metric)
            if name != "transfer":
                fields["model"] = "ad"
            return find(st.decisions(rows, geometry)[name], **fields)["passed"]

        for name, metric, m, c, k, term, field, value in (
                ("decision", "rank", "ad", "J", "rank", "E", "value", .01999),
                ("decision", "D", "ad", "J", "D", "T", "value", 0),
                ("decision", "yes_sep", "ad", "J_net", "yes_sep", "E", "lo", 0),
                ("decision", "rank", "ad", "J", "rank", "E", "lo", 0),
                ("residual", "rank", "ad", "J-half", "rank", "E", "hi", 0),
                ("residual", "D", "ad", "flat-x", "D", "E", "lo", 0),
                ("residual", "yes_sep", "ad", "r-x", "yes_sep", "E", "value", 0),
                ("transfer", "yes_sep", "ad", "center_qwen_net", "D", "E", "lo", 0),
                ("transfer", "rank", "ad-qwen", "center_qwen_net", "rank", "E", "lo", 0)):
            with self.subTest(name=name, c=c, k=k):
                row = find(rows, model=m, contrast=c, metric=k, term=term, support="R2")
                self.assertEqual(status(name, metric), 1)
                with patch.dict(row, {field: value}):
                    self.assertEqual(status(name, metric), 0)
        # Small J and positive flat can coexist with 90% loss after flattening.
        example = {"r-x":1., "flat-x":.1, "double-x":.2, "J":.1, "J-half":-.4, "flat-half":-.4}
        altered = [dict(z, **{k:example[z["contrast"]] for k in ("value","lo","hi")})
                   if z["contrast"] in example else z for z in rows]
        result = find(st.decisions(altered, geometry)["residual"], metric="D", model="ad")
        self.assertEqual((result["passed"], result["majority"]), (1,0))
        own = find(rows, model="ad", contrast="center_qwen_net", metric="rank", term="E", support="R1")
        with patch.dict(own, lo=-.003, value=-.002):
            rule = find(st.decisions(rows, geometry)["transfer"], metric="rank")
            self.assertEqual(rule["passed"], 1)
            self.assertEqual(rule["own_and_relative"], 0)
        for mode in ("adaptive", "fixed"):
            row = find(geometry, model="qwen", mode=mode, support="R2")
            with patch.dict(row, passed=0):
                self.assertEqual(status("decision"), int(mode != "adaptive"))
                self.assertEqual(status("residual"), int(mode != "adaptive"))
                self.assertEqual(status("transfer"), int(mode != "fixed"))

    def test_case_contract(self):
        rows = list(cases())
        for bad in (rows[1:], rows + rows[:1], []):
            with self.assertRaises(ValueError):
                st.index(bad)
        for fields in (dict(V_A=1), dict(N_dose2=0), dict(n_u=545), dict(code="other-code"),
                       dict(V_tie=0, V_changed_tie=1), dict(N_invalid=1, N_yes=1), dict(v=math.nan),
                       dict(support="R3"), dict(region="T"), dict(arm="unknown"), dict(N_A=math.inf)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                st.index([dict(rows[0], **fields)]+rows[1:])
        for fields in (dict(V_A=0), dict(N_dose2=.01)):
            with self.assertRaises(ValueError):
                st.index([rows[0], dict(rows[1], **fields)]+rows[2:])

    def test_entrypoint_provenance_and_no_clobber(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            src, out = root/"summary/magnitude", root/"summary/magnitude-stats"
            src.mkdir(parents=True)
            st.table(src/"cases.csv", list(cases()))
            meta = dict(stage="magnitude01", root=str(root), n=8, manifest=st.X_MANIFEST,
                        sha={"cases.csv": st.digest(src/"cases.csv")})
            st.write_json(src/"audit.json", meta)
            with patch.dict(st.X_GRAPH, pairs=8, products=4), patch("builtins.print"), patch.object(st, "DRAWS", 40):
                with self.assertRaises(ValueError):
                    st.run(root, src)
                with patch.dict(st.X_GRAPH, products=3), self.assertRaisesRegex(ValueError, "coverage"):
                    st.run(root, out)
                self.assertFalse(out.exists())
                st.run(root, out)
                audit = json.loads((out/"audit.json").read_text())
                self.assertEqual((audit["draws"], audit["seed"], len(audit["geometry"])), (40, 42, 8))
                self.assertEqual(audit["sha"], {p.name: st.digest(p) for p in out.glob("*.csv")})
                self.assertEqual(audit["inputs"][str(src/"cases.csv")], meta["sha"]["cases.csv"])
                with self.assertRaises(ValueError):
                    st.run(root, out)
                out.rename(root/"done")
                (src/"cases.csv").write_text("changed")
                with self.assertRaisesRegex(ValueError, "source audit"):
                    st.run(root, out)


if __name__ == "__main__":
    unittest.main()
