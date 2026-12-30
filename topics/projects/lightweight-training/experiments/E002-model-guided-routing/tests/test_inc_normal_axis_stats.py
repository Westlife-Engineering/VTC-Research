"""Synthetic C3 paired grid with unequal products. No real cases or devices."""
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_normal_axis_stats as st


def cases():
    for i, m, s, g, a in product(range(8), st.MODELS, st.SUPPORTS, st.REGIONS, st.ARMS):
        nt = (1, 3, 12)[i % 3]
        pair = dict(pair_id=str(i), product="AAABBCCD"[i], camera="C1", batch=str(i % 2),
                    bin="tiny" if i in (0, 2, 3) else "other", code="QS" if i in (3, 5) else "other",
                    same_p=int(i <= 4), n_t=nt, n_u=576-32*nt)
        active = g == "t"
        if m == "qwen":
            active = i in ((0, 1, 3) if s == "R1" else (0, 3)) if g == "t" else i == 6
        n = v = 1
        vc = nc = 0
        if a == "x":
            n = v = 0
        if a[0] in st.AXES:
            vc = -.125
            nc = 0
            if a[0] in st.TARGETS:
                nc = .375 if g == "t" else .125
                if active:
                    n = -2 if a[1] == "p" else 2
        yield dict(pair, model=m, support=s, region=g, arm=a, shard="part", v=v, n=n,
                   V_origin="test", N_origin="test", V_cos=vc, N_cos=nc,
                   V_yes=int(v > 0), N_yes=int(n > 0), V_invalid=int(a == "x" and i == 0),
                   N_invalid=int(a == "x" and i == 1), V_tie=int(a == "x" and i <= 1), N_tie=0,
                   V_changed_tie=int(a == "x" and i == 1), N_changed_tie=0)


class NormalAxisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tabs = st.summarize(*st.index(reversed(list(cases()))), True, draws=100)
        cls.main = {(z["stratum"], z["model"], z["support"], z["contrast"], z["term"], z["metric"]): z
                    for z in cls.tabs["main"]}

    def cell(self, c="H_a", t="E", k="rank", m="qwen", s="R1", name="all"):
        return self.main[name, m, s, c, t, k]

    def test_score_endpoints_then_subtract(self):
        self.assertEqual(len(self.main), len(self.tabs["main"]))
        self.assertEqual(self.cell(t="T")["value"], 3/16)
        self.assertEqual(self.cell(t="P")["value"], 1/16)
        self.assertEqual(self.cell()["value"], 2/16)
        self.assertEqual(self.cell(s="R2")["value"], 1/16)
        # Both signs keep V=1, but N=-2 or 2. Strict wins must contribute half, not one.
        expected = dict(N_m=-2, V_m=0, D=2, C=-1, rank=.5, N_yes=-.5, V_yes=0, yes_sep=.5)
        for k, v in expected.items():
            self.assertEqual(self.cell(k=k, m="ad")["value"], v)
            self.assertEqual(self.cell("H_a-H_b", k=k, m="ad")["value"], v)
            self.assertEqual(self.cell("H_a-H_o", k=k, m="ad")["value"], 0)
        self.assertEqual(self.cell("ap-r", k="N_m", m="ad")["value"], -3)
        self.assertEqual(self.cell("am-r", k="N_m", m="ad")["value"], 1)
        self.assertEqual(self.cell("r-x", "P", "N_m")["value"], 1)
        z = next(z for z in self.tabs["examples"] if z["model"] == "qwen" and z["support"] == "R1" and
                 z["pair_id"] == "6" and z["contrast"] == "H_a")
        self.assertEqual((z["T_rank"], z["P_rank"], z["E_rank"], z["E_N_m"]), (0, .5, -.5, 2))

    def test_natural_gaps_separate_from_signs(self):
        self.assertEqual(self.cell("a", "T", "cos_gap")["value"], .5)
        self.assertEqual(self.cell("a", "P", "cos_gap")["value"], .25)
        self.assertEqual(self.cell("a-w", "T", "cos_gap")["value"], .375)
        self.assertEqual(self.cell("a-w", "E", "cos_gap")["value"], .25)
        self.assertEqual(self.cell("w-b", "E", "cos_gap")["value"], 0)
        self.assertEqual(len(self.tabs["natural_examples"]), 8*4*15)
        z = next(z for z in self.tabs["product"] if z["contrast"] == "a-o" and z["term"] == "E")
        self.assertEqual((z["metric"], z["value"], z["omitted_value"]), ("cos_gap", 0, 0))

    def test_product_bootstrap_model_difference_and_subsets(self):
        self.assertEqual({(c, k) for _, m, s, c, t, k in self.main if m == "ad-qwen"},
                         {("H_a", k) for k in st.CROSS})
        weights = st.bootstrap(4, 100, 42)[1:]
        # Qwen effects by product are 1, .5, -.5, 0. AD is constant .5 per pair.
        draws = (weights @ [.5, .5, 1.5, .5])/(weights @ [3, 2, 2, 1])
        z = self.cell(m="ad-qwen")
        self.assertEqual(z["value"], 3/8)
        np.testing.assert_allclose([z["lo"], z["hi"]], np.quantile(draws, [.025, .975]))
        self.assertAlmostEqual(self.cell(name="product_equal")["value"], 1/12)
        self.assertEqual(self.cell(name="QS")["value"], .25)
        self.assertEqual(self.cell(name="same_p")["value"], 1.5/5)
        self.assertEqual(self.cell(name="changed_p")["value"], -.5/3)
        tiny = self.cell(name="tiny")
        den = weights @ [2, 1, 0, 0]
        used = den > 0
        self.assertEqual((tiny["n"], tiny["products"], tiny["draws"], tiny["value"]), (3, 2, used.sum(), 1/3))
        tiny_draws = (weights[used] @ [.5, .5, 0, 0])/den[used]
        np.testing.assert_allclose([tiny["lo"], tiny["hi"]], np.quantile(tiny_draws, [.025, .975]))
        z = next(z for z in self.tabs["product"] if z["product"] == "A" and z["model"] == "qwen" and
                 z["support"] == "R1" and z["contrast"] == "H_a" and z["metric"] == "rank" and z["term"] == "E")
        self.assertEqual((z["n"], z["value"], z["omitted_n"], z["omitted_value"]), (3, 1/3, 5, 0))

    def test_actual_transitions(self):
        def find(tab, **fields):
            return next(z for z in self.tabs[tab] if z["stratum"] == "all" and z["region"] == "t" and
                        z["model"] == "ad" and z["support"] == "R1" and all(z[k] == v for k, v in fields.items()))

        z = find("answers", arm="x")
        self.assertEqual((z["V_invalid"], z["N_invalid"], z["V_tie"], z["V_changed_tie"], z["rank_tie"]),
                         (1, 1, 2, 1, 8))
        for c in ("ap-r", "ap-am"):
            for k, added, lost in (("rank", 8, 0), ("N_yes", 0, 8), ("N_correct", 8, 0), ("V_yes", 0, 0)):
                z = find("changes", contrast=c, metric=k)
                self.assertEqual((z["n"], z["added"], z["lost"]), (8, added, lost))
        self.assertEqual(find("changes", contrast="r-x", metric="N_correct")["lost"], 7)
        self.assertFalse(any("H_" in z["contrast"] for z in self.tabs["changes"]))

    def test_gates_need_both_supports_and_geometry(self):
        main = [row for row in self.tabs["main"] if row["stratum"] == "all"]

        def edit(c, t, k, field, val=0, m="ad"):
            key = self.cell(c, t, k, m, "R2")
            rows = [dict(z, **{field: val}) if z is key else z for z in main]
            return st.decisions(rows, True)

        z = self.tabs["decision"][0]
        self.assertEqual((z["model"], z["a_main"], z["a_specific"], z["both_specific"],
                          z["a_natural"], z["practical"]), ("ad", 1, 1, 1, 1, 1))
        failed = st.decisions(main, False)["decision"][0]
        self.assertFalse(any(failed[k] for k in ("a_main", "o_main", "a_natural", "both_specific", "practical")))
        for t, k, field in (("T", "N_m", "hi"), ("E", "N_m", "hi"), ("E", "D", "lo")):
            q = edit("H_a", t, k, field)["decision"][0]
            self.assertEqual((q["a_main"], q["a_specific"], q["o_main"], q["practical"]), (0, 0, 1, 0))
        for a, b, (t, field) in product(st.TARGETS, st.CONTROLS, (("T", "value"), ("E", "hi"))):
            q = edit(f"H_{a}-H_{b}", t, "N_m", field)["decision"][0]
            self.assertEqual((q[a+"_main"], q[a+"_specific"], q["both_specific"]), (1, 0, 0))
            self.assertEqual(q["practical"], int(a == "o"))
        for t in ("T", "E"):
            q = edit("a", t, "cos_gap", "lo")["decision"][0]
            self.assertEqual((q["a_natural"], q["a_specific"], q["o_natural"]), (0, 1, 1))
        for t, k, field, value, passed in (("T", "N_yes", "value", -.02, 1), ("T", "N_yes", "value", -.0199, 0),
                                           ("T", "N_yes", "hi", 0, 0), ("T", "V_yes", "lo", -.02, 0),
                                           ("E", "yes_sep", "lo", 0, 0)):
            q = edit("ap-r", t, k, field, value)["decision"][0]
            self.assertEqual((q["a_specific"], q["practical"]), (1, passed))
        table = edit("H_a", "E", "rank", "lo", m="ad-qwen")["model_diff"]
        self.assertEqual(next(z for z in table if z["term"] == "E" and z["metric"] == "rank")["ad_higher"], 0)

    def test_invalid_grid_or_cosines(self):
        rows = list(cases())
        for bad in ([], rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                st.index(bad)
        for patch_ in (dict(arm="cp"), dict(model="other"), dict(region="T"), dict(support="R3"),
                       dict(n_t=2, n_u=512), dict(n_u=575), dict(code="QS"), dict(same_p=0), dict(same_p=2),
                       dict(n=float("nan")), dict(v=float("inf")), dict(V_changed_tie=1, V_tie=0),
                       dict(V_invalid=1, V_yes=1), dict(N_cos=.001)):
            with self.subTest(patch_=patch_), self.assertRaises(ValueError):
                st.index([dict(rows[0], **patch_)] + rows[1:])
        for j, value in ((2, 1.001), (3, float("nan")), (2, .25), (3, -.5)):
            with self.assertRaisesRegex(ValueError, "cosine"):
                st.index([*rows[:j], dict(rows[j], V_cos=value), *rows[j+1:]])

    def test_fresh_audited_entrypoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            src, out = root/"summary/normal-axis", root/"summary/normal-axis-stats"
            src.mkdir(parents=True)
            st.table(src/"cases.csv", list(cases()))
            meta = dict(stage="normalaxis01", manifest=st.X_MANIFEST, n=8, geometry_pass=False,
                        sha={"cases.csv": st.digest(src/"cases.csv")})
            with patch.dict(st.X_GRAPH, pairs=8, products=4, changed=3), patch("builtins.print"), \
                    patch.object(st, "DRAWS", 100):
                with self.assertRaises(ValueError):
                    st.run(root, src)
                for patch_ in (dict(stage="other"), dict(geometry_pass=1), dict(manifest="other")):
                    st.write_json(src/"audit.json", dict(meta, **patch_))
                    with self.assertRaisesRegex(ValueError, "source audit"):
                        st.run(root, out)
                st.write_json(src/"audit.json", meta)
                with patch.dict(st.X_GRAPH, changed=4), self.assertRaisesRegex(ValueError, "coverage"):
                    st.run(root, out)
                self.assertFalse(out.exists())
                st.run(root, out)
                audit = json.loads((out/"audit.json").read_text())
                self.assertEqual((audit["n"], audit["same_p"], audit["cases"], audit["seed"], audit["draws"]),
                                 (8, 5, 8*96, 42, 100))
                self.assertEqual(audit["sha"], {p.name: st.digest(p) for p in out.glob("*.csv")})
                self.assertEqual(audit["inputs"][str(src/"cases.csv")], meta["sha"]["cases.csv"])
                self.assertFalse(audit["geometry_pass"])
                self.assertFalse(any(row["a_specific"] for row in audit["decision"]))
                with self.assertRaises(ValueError):
                    st.run(root, out)
                out.rename(root/"done")
                (src/"cases.csv").write_text("altered")
                with self.assertRaisesRegex(ValueError, "source audit"):
                    st.run(root, out)


if __name__ == "__main__":
    unittest.main()
