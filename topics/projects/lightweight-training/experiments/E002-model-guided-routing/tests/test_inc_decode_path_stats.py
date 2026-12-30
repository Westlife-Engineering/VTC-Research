"""C2 synthetic CPU checks. No real inputs or model execution."""
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_decode_path_stats as st


def cases():
    wins = dict(aa="01347", bb="0", ab="134", ba="01", cc="25", dd="6", cd="136", dc="0137",
                ee="167", ff="2", ac="01", ca="2567")
    for i, m, g, a, f in product(range(8), st.MODELS, st.REGIONS, st.ARMS, wins):
        nt = (1, 3, 12)[i % 3]
        pair = dict(pair_id=str(i), product="AAABBCCD"[i], camera="C1", batch=f"expand_{1+i%2}",
                    bin="tiny" if i in (0, 2, 3) else "other", code="QS" if i in (3, 5) else "other",
                    anchor="R1" if i in (2, 4, 6) else "R2", same_p=int(i < 5), n_t=nt, n_u=576-32*nt)
        opened = (str(i) in wins[f] or (f == "aa" and m == "ad")) if g == "t" else (f in ("aa", "ba") and i == 2)
        v = 2*int(opened and a == "r")
        special = (g, a, f) == ("t", "x", "aa")
        yield dict(pair, model=m, region=g, arm=a, flow=f, v=v, n=0, V_yes=int(v > 0),
                   N_yes=int(special and i == 3), N_invalid=int(special and i == 2),
                   V_invalid=int(special and i == 1), V_tie=int(special and i <= 1), N_tie=0,
                   V_changed_tie=int(special and i == 1), N_changed_tie=0)


def find(rows, **fields):
    hit, = (z for z in rows if all(z[k] == v for k, v in fields.items()))
    return hit


def gates(edits=()):
    rows = []
    for s, c, t, k in product(st.SUPPORTS, ("I", "I-number", "Q", "B", "Q_c", "Q_w", "B_c", "B_w", "Q-B"),
                             ("T", "E"), ("rank", "D", "V_yes", "N_yes", "N_m")):
        z = dict(stratum="all", model="ad", support=s, term=t, metric=k, contrast=c, value=.03, lo=.01, hi=.1)
        if k in ("N_m", "N_yes"):
            z.update(value=-.02, lo=-.1, hi=-.001)
        if k == "V_yes":
            z.update(value=0, lo=-.02)
        rows.extend([z, dict(z, model="qwen")])
    for c, t, k, field, value in edits:
        find(rows, model="ad", support="R2", contrast=c, term=t, metric=k)[field] = value
    result = st.decisions(rows)
    return {z["contrast"]: z for z in result["decision"] if z["model"] == "ad"}, find(result["strength"], model="ad")


class DecodePathStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tabs = st.summarize(*st.index(reversed(list(cases()))), draws=100)
        cls.main = {(z["stratum"], z["model"], z["support"], z["contrast"], z["term"], z["metric"]): z
                    for z in cls.tabs["main"]}

    def cell(self, c="I", s="R1", t="E", k="rank", m="qwen", name="all"):
        return self.main[name, m, s, c, t, k]

    def test_order_and_direct_components(self):
        self.assertEqual(len(self.main), len(self.tabs["main"]))
        self.assertEqual(self.cell("x.aa", "flow", "T")["value"], 0)
        self.assertEqual(self.cell("r.aa", "flow", "T")["value"], 5/8)
        self.assertEqual(self.cell("L.aa", "flow")["value"], 4/8)
        for t, expected in (("T", 4/8), ("P", 1/8), ("E", 3/8)):
            self.assertEqual(self.cell(t=t)["value"], expected)
            self.assertEqual(self.cell(t=t, k="D")["value"], 2*expected)
            self.assertEqual(self.cell(t=t, k="V_m")["value"], 2*expected)
            self.assertEqual(self.cell(t=t, k="C")["value"], expected)
        self.assertEqual(self.cell(k="N_yes")["value"], -1/8)
        self.assertEqual(self.cell(k="yes_sep")["value"], 4/8)
        for c, n in (("Q_c", 3), ("Q_w", 2), ("B_c", 1), ("B_w", 0), ("Q", 2.5), ("B", .5),
                     ("Q-B", 2), ("penalty", 1), ("I-number", 1), ("swap_I", 2)):
            self.assertEqual(self.cell(c)["value"], n/8, c)
        self.assertEqual(self.cell("I", "R2")["value"], 1/8)
        self.assertEqual(self.cell("Q", "R2")["value"], 0)
        self.assertEqual(self.cell("B", "R2")["value"], 1/8)
        self.assertEqual(self.cell("swap_I", "R2")["value"], -2/8)
        self.assertEqual(self.cell("number", "control")["value"], 2/8)
        self.assertEqual(self.cell("swap_penalty", "control")["value"], 0)
        ex = find(self.tabs["examples"], model="qwen", support="R1", pair_id="2", contrast="I")
        self.assertEqual((ex["T_rank"], ex["P_rank"], ex["E_rank"], ex["E_D"], ex["n_u"]), (0, 1, -1, -2, 192))

    def test_paths_hold_for_each_pair_and_each_term(self):
        rng = np.random.default_rng(33)
        raw = {a+"."+f: rng.normal(size=(16, 2)) for a, f in product(st.ARMS, st.FLOWS)}
        effects = st.effects(raw)
        for s, (c, w) in st.SUPPORTS.items():
            np.testing.assert_allclose(effects[s, "I"], effects[s, "Q"]+effects[s, "B"], atol=1e-14)
            np.testing.assert_allclose(effects[s, "Q-B"], effects["flow", "L."+c+w]-effects["flow", "L."+w+c])
            np.testing.assert_allclose(effects[s, "penalty"], effects[s, "Q_c"]-effects[s, "Q_w"])
            np.testing.assert_allclose(effects[s, "swap_Q_c"]-effects[s, "swap_Q_w"],
                                       effects["control", "swap_penalty"])

    def test_joint_product_draws(self):
        w = st.bootstrap(4, 100, 42)[1:]
        den = w @ [3, 2, 2, 1]
        for cell, totals in ((self.cell(m="ad-qwen"), [1, 0, 2, 0]),
                             (self.cell("I-number"), [0, 2, -1, 0]), (self.cell("Q-B"), [0, 2, 0, 0])):
            self.assertEqual(cell["value"], sum(totals)/8)
            np.testing.assert_allclose([cell["lo"], cell["hi"]], np.quantile((w @ totals)/den, [.025, .975]))
        self.assertEqual({k for _, m, s, c, t, k in self.main if m == "ad-qwen"}, set(st.CROSS))
        self.assertEqual(self.cell(name="product_equal")["value"], .5)
        for name, n, v in (("same_p", 5, 2/5), ("changed_p", 3, 1/3), ("QS", 2, .5), ("tiny", 3, 0),
                           ("anchor_R1", 3, 0), ("anchor_R2", 5, 3/5), ("expand_1", 4, 0), ("expand_2", 4, 3/4)):
            z = self.cell(name=name)
            self.assertEqual((z["n"], z["value"]), (n, v), name)
        z = find(self.tabs["product"], model="qwen", support="R1", contrast="I", metric="rank", term="E", product="B")
        self.assertEqual((z["value"], z["n"], z["omitted_value"], z["omitted_n"]), (1, 2, 1/6, 6))

    def test_transitions_and_ties(self):
        head = dict(stratum="all", region="t", model="qwen")
        a = find(self.tabs["answers"], endpoint="x.aa", **head)
        self.assertEqual((a["V_tie"], a["V_changed_tie"], a["rank_tie"], a["N_correct"]), (2, 1, 8, 6))
        for side, rescued, n21 in (("V", 5, 1), ("N", 2, 0), ("rank", 5, 5)):
            z = find(self.tabs["changes"], side=side, before="x.aa", after="r.aa", **head)
            self.assertEqual((z["rescued"], z["lost"], z["n21"]), (rescued, 0, n21))
            self.assertEqual(sum(z[f"n{i}{j}"] for i, j in product(range(3), repeat=2)), 8)
        z = find(self.tabs["changes"], side="V", before="r.ca", after="r.aa", **head)
        self.assertEqual((z["rescued"], z["lost"]), (4, 3))
        ex = find(self.tabs["examples"], model="qwen", support="flow", pair_id="1", contrast="x.aa")
        self.assertEqual((ex["T_V_invalid"], ex["T_V_tie"], ex["T_rank_tie"]), (1, 1, 1))
        ids = {(z["before"], z["after"], z["side"], z["model"], z["region"], z["stratum"])
               for z in self.tabs["changes"]}
        self.assertEqual(len(ids), len(self.tabs["changes"]))

    def test_grid_integrity(self):
        rows = list(cases())
        for bad in (rows[1:], rows + rows[:1], []):
            with self.assertRaises(ValueError):
                st.index(bad)
        for edit in (dict(model="new"), dict(flow="da"), dict(region="T"), dict(arm="y"), dict(anchor="R1"),
                     dict(same_p=0), dict(same_p=2), dict(batch="x"), dict(product="D"), dict(n_u=0),
                     dict(n_t=13, n_u=160), dict(V_invalid=1, V_yes=1), dict(N_changed_tie=1),
                     dict(V_tie=-1), dict(v=float("nan")), dict(n=float("inf"))):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                st.index([dict(rows[0], **edit)] + rows[1:])

    def test_distinct_total_and_number_gates(self):
        baseline, strength = gates()
        self.assertEqual([z["passed"] for z in baseline.values()], [1, 1, 1])
        self.assertEqual(strength["Q_stronger"], 1)
        for edit in (("E", "rank", "value", .02999), ("E", "rank", "lo", 0),
                     ("T", "rank", "value", 0), ("T", "D", "value", 0)):
            flags, strength = gates([("I", *edit)])
            self.assertFalse(any(z["passed"] for z in flags.values()))
            self.assertFalse(strength["Q_stronger"])
        flags, _ = gates([("I-number", "E", "rank", "lo", 0)])
        for z in flags.values():
            self.assertEqual((z["passed"], z["I_over_number_point"], z["object_related"]), (1, 1, 0))
        flags, _ = gates([("I", "T", "rank", "lo", -.1), ("Q", "T", "D", "lo", -.1)])
        self.assertTrue(flags["Q"]["passed"])

    def test_mixed_path_and_verification_failures(self):
        for c, t, k, field in (("Q_c", "E", "rank", "value"), ("Q_w", "E", "rank", "value"),
                                ("Q", "E", "rank", "lo"), ("Q", "T", "rank", "value"), ("Q", "T", "D", "value")):
            flags, strength = gates([(c, t, k, field, 0)])
            self.assertEqual((flags["Q"]["passed"], flags["B"]["passed"], strength["Q_stronger"]), (0, 1, 0))
        flags, _ = gates([("Q_w", "E", "rank", "value", -.01), ("B_w", "E", "rank", "value", -.01)])
        self.assertEqual([flags[c]["passed"] for c in ("I", "Q", "B")], [1, 0, 0])
        flags, strength = gates([("Q-B", "E", "rank", "lo", 0)])
        self.assertEqual((flags["Q"]["normal_verification"], strength["Q_stronger"], strength["B_stronger"]), (1, 0, 0))
        for term in ("T", "E"):
            for k, field, value in (("N_m", "hi", 0), ("N_yes", "value", 0), ("V_yes", "value", -.001)):
                flags, _ = gates([("Q", term, k, field, value)])
                self.assertEqual((flags["Q"]["passed"], flags["Q"]["normal_verification"]), (1, 0))

    def test_better_diagonals_are_not_path_evidence(self):
        rows = list(cases())
        for z in rows:
            f = z["flow"]
            good = f in ("aa", "cc") or (f in ("bb", "dd") and z["pair_id"] in ("0", "3", "5"))
            v = int(good and z["arm"] == "r" and z["region"] == "t")
            z.update(v=v, V_yes=v)
        tabs = st.summarize(*st.index(rows), draws=100)
        self.assertTrue(all(z["diagonals_higher"] and z["Q_reversal"] and z["B_reversal"]
                            for z in tabs["reverse"]))
        for z in tabs["decision"]:
            self.assertTrue(z["E_rank_lower"] and z["T_D_positive"] and z["T_rank_positive"])
            self.assertEqual(z["passed"], int(z["contrast"] == "I"))
        self.assertFalse(any(z["contrast"].startswith("swap_") for z in tabs["model_diff"]))

    def test_cli_source_and_output_checks(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            src, out = root/"summary/decode-path", root/"summary/decode-path-stats"
            src.mkdir(parents=True)
            st.table(src/"cases.csv", list(cases()))
            meta = dict(root=str(root), stage="decodepath01", n=8, manifest=st.X_MANIFEST,
                        sha={"cases.csv": st.digest(src/"cases.csv")})
            with patch.dict(st.EXPECTED, n=8, products=4, same_p=5, R1=3, R2=5), patch.object(st, "DRAWS", 100), \
                    patch("builtins.print"):
                with self.assertRaises(ValueError):
                    st.run(root, src)
                st.write_json(src/"audit.json", dict(meta, stage="other"))
                with self.assertRaisesRegex(ValueError, "source audit"):
                    st.run(root, out)
                st.write_json(src/"audit.json", meta)
                with patch.dict(st.EXPECTED, same_p=4), self.assertRaisesRegex(ValueError, "coverage"):
                    st.run(root, out)
                self.assertFalse(out.exists())
                st.run(root, out)
                audit = json.loads((out/"audit.json").read_text())
                self.assertEqual(audit["sha"], {p.name: st.digest(p) for p in out.glob("*.csv")})
                self.assertEqual(audit["inputs"][str(src/"cases.csv")], meta["sha"]["cases.csv"])
                self.assertEqual(len(audit["decision"]), 6)
                with self.assertRaises(ValueError):
                    st.run(root, out)
                out.rename(root/"done")
                (src/"cases.csv").write_text("altered")
                with self.assertRaisesRegex(ValueError, "source audit"):
                    st.run(root, out)


if __name__ == "__main__":
    unittest.main()
