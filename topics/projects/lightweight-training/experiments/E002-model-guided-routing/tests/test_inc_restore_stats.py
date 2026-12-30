"""S10. Synthetic paired graph and boundary checks only."""
import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_restore_stats as st


def cases():
    # Unequal degrees, two equal-size edges, an isolate and a zero-U readout.
    nt = [1, 1, 2, 1, 1, 2, 1, 1]
    edges = [(0, 1), (0, 2), (3, 4), (5, 6)]
    keys = [(i, None) for i in range(8)] + edges + [(j, i) for i, j in edges]
    for (i, j), s, m, r, a in product(keys, st.SUPPORTS, st.MODELS, st.ROUTES, st.ARMS):
        t, p = nt[i], nt[i if j is None else j]
        z = dict(pair_id=str(i), peer="" if j is None else str(j), support=s, model=m, route=r, arm=a,
                 product="AAABBCCD"[i], camera="C1", batch=str(i % 2), n_t=t, n_p=p,
                 bin="tiny" if i in (0, 2, 3) else "large", code="QS" if i in (3, 5) else "other")
        for side in st.SIDES:
            q = (576-16*(t+p), 0, 0) if r == "u" else (576-16*(t+p), 16*t, 16*p)
            if r == "k":
                q = (0, 7, 5) if i == 7 else (9, 2, 1)
            z.update({side+"_"+k: count for k, count in zip("utp", q, strict=True)})
        affected = i in {"u": (0, 1, 3) if s == "R1" else (0, 3), "d": (0,), "k": ()}[r]
        drop = a == "t" and (affected if m == "qwen" else i != 7)
        bad_n = int(a == "t" and i == 2)
        yield dict(z, v=int(not drop), n=0, V_yes=int(not drop), N_yes=0,
                   V_invalid=int(drop and i == 3), N_invalid=bad_n, V_tie=int(drop),
                   N_tie=0, V_changed_tie=int(drop and i == 1), N_changed_tie=0)


def decision_data():
    # Native u passes. Original d upper endpoint is below .05, native k fails, AD k passes.
    for method, subset in (("original", "all"), ("swap", "all"), ("swap", "same")):
        for m, s, r, metric, term in product((*st.MODELS, "ad-qwen"), st.SUPPORTS, (*st.ROUTES, "u-d"),
                                            ("rank", "yes_sep", "D"), ("E", "rt-t")):
            v = .02 if metric == "yes_sep" else .05
            lo, hi = .001, .1
            if m == "qwen" and r in ("d", "k") and (metric, term) == ("rank", "E"):
                v, lo, hi = .001, -.01, .049
            yield dict(method=method, stratum=subset, model=m, route=r, support=s, metric=metric,
                       term=term, value=v, lo=lo, hi=hi)


def gate(model, route, edits=()):
    rows = list(decision_data())
    for where, field, new in edits:
        target = [z for z in rows if all(z[k] == v for k, v in where.items())]
        if len(target) != 1:
            raise AssertionError(where)
        target[0][field] = new
    return next(z for z in st.decisions(rows) if z["model"] == model and z["route"] == route)


class RestoreStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        grid = st.index(reversed(list(cases())))
        cls.graph = st.inventory(*grid[:2])
        cls.tabs = st.summarize(*grid, draws=100)
        cls.main = {(z["method"], z["stratum"], z["model"], z["support"], z["route"], z["metric"], z["term"]): z
                    for z in cls.tabs["main"]}

    def result(self, method="swap", subset="all", m="qwen", s="R1", r="u", k="rank", t="E"):
        return self.main[method, subset, m, s, r, k, t]

    def test_geometry_and_strata(self):
        self.assertEqual(self.graph, dict(pairs=8, covered=7, edges=4, groups=3, products=3,
                                         equal_edges=2, equal_covered=4, equal_products=2))
        self.assertEqual(len(self.main), len(self.tabs["main"]))
        self.assertEqual(self.result("original")["value"], 3/8)
        self.assertEqual(self.result("original", "covered")["value"], 3/7)
        self.assertEqual(self.result("original", "edge_weighted")["value"], .5)
        self.assertEqual(self.result()["value"], .5)
        self.assertEqual(self.result(subset="same")["value"], .75)
        self.assertEqual(self.result(subset="larger")["value"], 0)
        self.assertEqual(self.result(subset="smaller")["value"], .5)
        tiny = self.result(subset="tiny")
        self.assertEqual((tiny["n"], tiny["directions"], tiny["pairs"], tiny["products"]), (3, 4, 3, 2))
        self.assertAlmostEqual(tiny["value"], (1+.5+1)/3)
        self.assertEqual(self.result(subset="QS")["value"], .5)
        self.assertAlmostEqual(self.result(subset="product_equal")["value"], (.75+.5+0)/3)
        self.assertEqual(self.result(s="R2")["value"], 3/8)
        self.assertEqual(self.result(k="rank_tie", t="t")["value"], .5)
        self.assertEqual(self.result(k="D", t="t-a")["value"], -.5)
        self.assertEqual(self.result(k="C", t="rt-t")["value"], .25)
        self.assertEqual(self.result(k="yes_sep", t="rp-p")["value"], 0)

    def test_paired_interactions_whole_product_intervals_and_deletion(self):
        x = self.result(r="u-d")
        self.assertEqual(x["value"], .25)
        self.assertEqual(self.result(r="d-k")["value"], .25)
        self.assertEqual(self.result(m="ad-qwen", r="u-d")["value"], -.25)
        self.assertEqual(self.result(m="ad-qwen")["value"], .5)
        self.assertNotIn(("swap", "all", "ad-qwen", "R1", "u", "D", "E"), self.main)
        w = st.bootstrap(4, 100, 42)[1:]
        den = w @ [2, 1, 1, 0]
        ok = den > 0
        direct = (w[ok] @ [.5, .5, 0, 0])/den[ok]
        self.assertEqual(x["draws"], ok.sum())
        np.testing.assert_allclose([x["lo"], x["hi"]], np.quantile(direct, [.025, .975]))
        z = next(z for z in self.tabs["product"] if z["method"] == "swap" and z["product"] == "A"
                 and z["model"] == "qwen" and z["support"] == "R1" and z["route"] == "u"
                 and z["metric"] == "rank" and z["term"] == "E")
        self.assertEqual((z["n"], z["value"], z["omitted_n"], z["omitted_value"]), (2, .75, 2, .25))

    def test_zero_U_and_invalid_answers_remain_in_denominator(self):
        def find(key, **attrs):
            return next(z for z in self.tabs[key] if z["method"] == "original" and z["support"] == "R1"
                        and all(z[k] == v for k, v in attrs.items()))

        self.assertEqual(find("rows", side="N", route="k", region="u")["zero"], 1)
        self.assertEqual(self.result("original", r="k", m="ad")["value"], 7/8)
        v = dict(model="qwen", route="u", arm="t")
        a = find("answers", **v)
        self.assertEqual((a["V_invalid"], a["N_invalid"], a["V_tie"], a["V_changed_tie"]), (1, 1, 3, 1))
        self.assertEqual(find("changes", **v, reference="rt", metric="N_correct")["lost"], 1)
        self.assertEqual(find("changes", **v, reference="rt", metric="N_yes")["added"], 0)
        self.assertEqual(find("changes", **v, reference="a", metric="V_yes")["lost"], 3)


    def test_reject_case_drift(self):
        rows = list(cases())

        def change(match, **patches):
            z = next(z for z in rows if all(z[k] == v for k, v in match.items()))
            return [dict(z, **patches) if y is z else y for y in rows]

        for name, bad in (
            ("missing", rows[:-1]), ("duplicate", rows + rows[-1:]),
            ("missing reverse", [z for z in rows if (z["pair_id"], z["peer"]) != ("1", "0")]),
            ("wrong camera", [dict(z, camera="C2") if z["pair_id"] == "2" else z for z in rows]),
            ("role", change({}, N_yes=2)), ("tie", change({}, N_changed_tie=1)),
            ("invalid", change({}, V_invalid=1)), ("nonfinite", change({}, v=float("nan"))),
            ("budget", change(dict(route="u"), V_t=16)), ("field", change({}, n_t=0)),
            ("identity", change({}, code="QS")), ("arm", change({}, arm="unknown")),
            ("original", change(dict(route="k", peer="1", arm="a"), n=-1)),
            ("zero U", change(dict(route="k", pair_id="7", arm="rp"), n=-1)),
            ("fixed T", [dict(z, V_t=1, V_p=2) if z["route"] == "k" and z["peer"] == "1" else z
                         for z in rows]),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                st.index(bad)

    def test_direct_sign_and_false_positive_confound(self):
        values = np.array([[0, 1, 0, 1, 1], [0, 0, 1, 1, 0]], float)
        x = st.effects(values)
        np.testing.assert_array_equal(x["rt-t"], [0, 1])
        np.testing.assert_array_equal(x["rp-p"], [1, -1])
        np.testing.assert_array_equal(x["E"], [-1, 2])
        # A positive E driven by placebo deterioration cannot replace a positive direct effect.
        z = dict(method="original", stratum="all", model="ad", route="k", support="R2")
        for metric, term, field, value in (
                ("rank", "E", "value", .0499), ("rank", "E", "lo", 0),
                ("rank", "rt-t", "lo", 0), ("D", "rt-t", "lo", 0),
                ("yes_sep", "E", "value", .0199), ("yes_sep", "rt-t", "value", 0)):
            self.assertEqual(gate("ad", "k", [(dict(z, metric=metric, term=term), field, value)])["primary"], 0)
        self.assertEqual(gate("ad", "k")["primary"], 1)

    def test_reciprocal_sensitivity_and_transfer(self):
        z = dict(method="swap", stratum="all", model="ad", route="k", support="R1", metric="rank", term="E")
        self.assertEqual(gate("ad", "k")["transfer_ad_robust"], 1)
        for metric, term, field in (("rank", "E", "lo"), ("rank", "rt-t", "value"),
                                    ("D", "rt-t", "value"), ("yes_sep", "rt-t", "value")):
            a = gate("ad", "k", [(dict(z, metric=metric, term=term), field, 0)])
            self.assertEqual((a["primary"], a["swap"], a["status"]), (1, 0, "original_only"))
        a = gate("ad", "k", [(dict(z, stratum="same"), "value", 0)])
        self.assertEqual((a["status"], a["transfer_screen"], a["transfer_ad_robust"]), ("mixed", 1, 0))
        cross = dict(z, method="original", model="ad-qwen")
        self.assertEqual(gate("ad", "k", [(cross, "lo", 0)])["transfer_screen"], 0)
        native = [dict(z, model="qwen", method="original", support=s) for s in st.SUPPORTS]
        both = [(k, field, v) for k in native for field, v in (("value", .05), ("lo", .01))]
        self.assertEqual(gate("qwen", "k", both)["native_28_screen"], 1)
        self.assertEqual(gate("ad", "k", both)["transfer_screen"], 0)

    def test_backup_upper_bound_and_joint_direction(self):
        z = dict(stratum="all", model="qwen", support="R2", metric="rank", term="E")
        self.assertEqual(gate("qwen", "u")["backup_status"], "point_consistent")
        for name, route, field, v in (("original", "d", "hi", .05), ("original", "u-d", "lo", 0),
                                      ("swap", "u", "value", 0), ("swap", "d", "value", .05),
                                      ("swap", "u-d", "value", 0)):
            a = gate("qwen", "u", [(dict(z, method=name, route=route), field, v)])
            self.assertEqual((a["primary"], a["backup_screen"]), (1, 0))
        a = gate("qwen", "u", [(dict(z, method="swap", route="u-d", stratum="same"), "value", 0)])
        self.assertEqual((a["backup_status"], a["backup_screen"]), ("mixed", 1))

    def test_independence_requires_direct_and_cross_checks(self):
        z = dict(method="swap", stratum="all", model="qwen", route="u", support="R1", metric="rank", term="E")
        a = gate("qwen", "u", [(z, "lo", -.05), (dict(z, term="rt-t"), "value", -.02)])
        self.assertEqual((a["backup_screen"], a["backup_and_u_robust"]), (1, 0))
        cross = dict(z, model="ad-qwen", route="k")
        a = gate("ad", "k", [(cross, "value", -.05), (cross, "lo", -.1)])
        self.assertEqual((a["transfer_ad_robust"], a["transfer_with_delta"]), (1, 0))

    def test_audited_entrypoint(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, out = root/"summary/restore", root/"summary/restore-stats"
            src.mkdir(parents=True)
            rows = [dict(z, product="C") if z["pair_id"] == "7" else z for z in cases()]
            st.table(src/"cases.csv", rows)
            meta = dict(n=8, manifest=st.X_MANIFEST, sha={"cases.csv": st.digest(src/"cases.csv")})
            st.write_json(src/"audit.json", meta)
            summarize = st.summarize
            with patch.object(st, "X_GRAPH", dict(self.graph, changed=0)), \
                    patch.object(st, "summarize", side_effect=lambda *x: summarize(*x, draws=50)), \
                    patch("builtins.print"):
                with self.assertRaises(ValueError):
                    st.run(root, root/"other")
                with patch.dict(st.X_GRAPH, edges=3), self.assertRaisesRegex(ValueError, "graph"):
                    st.run(root, out)
                self.assertFalse(out.exists())
                st.run(root, out)
                audit = json.loads((out/"audit.json").read_text())
                self.assertEqual(audit["graph"], self.graph)
                self.assertEqual(len(audit["decision"]), 6)
                self.assertEqual(audit["sha"], {p.name: st.digest(p) for p in out.glob("*.csv")})
                with self.assertRaises(ValueError):
                    st.run(root, out)
            with patch.object(st, "X_GRAPH", self.graph):
                (src/"cases.csv").write_text("bad")
                # Use a fresh location so the content check is actually reached.
                out.rename(root/"done")
                with self.assertRaisesRegex(ValueError, "source audit"):
                    st.run(root, out)


if __name__ == "__main__":
    unittest.main()
