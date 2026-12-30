"""C1. Synthetic paired X rows, no model, GPU or dataset."""
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_recipient_stats as st


def cases():
    for i, m, s, region, a in product(range(8), st.MODELS, st.SUPPORTS, st.REGIONS, st.ARMS):
        nt = (1, 3, 12)[i % 3]
        pair = dict(pair_id=str(i), product="AAABBCCD"[i], camera="C1", batch=str(i % 2),
                    bin="tiny" if i in (0, 2, 3) else "other", code="QS" if i in (3, 5) else "other",
                    n_t=nt, n_u=576-32*nt)
        affected = i < 7 if m == "ad" else i in ((0, 1, 3) if s == "R1" else (0, 3))
        v = 0
        if a == "r":
            v = int(affected if region == "t" else i == 2)
        if region == "t" and a in ("h", "v"):
            v = 3 if a == "h" else -1
        closed = region == "t" and a == "x"
        yield dict(pair, model=m, support=s, region=region, arm=a, v=v, n=0,
                   V_yes=int(v > 0), N_yes=int(closed and i == 3),
                   V_invalid=int(closed and i == 3), N_invalid=int(closed and i == 2),
                   V_tie=int(closed and i <= 1), N_tie=0,
                   V_changed_tie=int(closed and i == 1), N_changed_tie=0)


def decision_data():
    for m, s, (y, a), term, k in product((*st.MODELS, "ad-qwen"), st.SUPPORTS, st.COMPARISONS,
                                         ("E", "T"), ("rank", "D")):
        if m == "ad-qwen" and k == "D":
            continue
        bounded = y == "r" and a == "w"
        yield dict(stratum="all", model=m, support=s, contrast=y+"-"+a, metric=k, term=term,
                   value=.01 if bounded else .05, lo=.001, hi=.049 if bounded else .1)


def gate(table, contrast, edits=()):
    rows = list(decision_data())
    for model, c, term, k, field, value in edits:
        z, = [z for z in rows if (z["model"], z["contrast"], z["term"], z["metric"], z["support"])
              == (model, c, term, k, "R2")]
        z[field] = value
    return next(z for z in st.decisions(rows)[table] if z.get("model", "ad") == "ad" and
                z.get("contrast", z.get("arm")) == contrast and z.get("term", "E") == "E")


class RecipientStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tabs = st.summarize(*st.index(reversed(list(cases()))), draws=100)
        cls.main = {(z["stratum"], z["model"], z["support"], z["contrast"], z["term"], z["metric"]): z
                    for z in cls.tabs["main"]}

    def cell(self, c="r-x", t="E", k="rank", m="qwen", s="R1", name="all"):
        return self.main[name, m, s, c, t, k]

    def test_pairing_and_raw_margins(self):
        self.assertEqual(len(self.main), len(self.tabs["main"]))
        self.assertEqual(self.cell(t="T")["value"], 3/8)
        self.assertEqual(self.cell(t="P")["value"], 1/8)
        self.assertEqual(self.cell()["value"], 2/8)
        self.assertEqual(self.cell(s="R2")["value"], 1/8)
        self.assertEqual(self.cell(k="D")["value"], 2/8)
        self.assertEqual(self.cell(k="C")["value"], 1/8)
        self.assertEqual(self.cell(k="V_m")["value"], 2/8)
        self.assertEqual(self.cell(k="N_m")["value"], 0)
        self.assertEqual(self.cell(k="yes_sep")["value"], 3/8)
        self.assertEqual(self.cell("x", "T", "rank_tie")["value"], 1)
        # h and v have margins 3 and -1. Thresholding the mean would wrongly give 1.
        self.assertEqual(self.cell("w", "T")["value"], .5)
        self.assertEqual(self.cell("w", "T", "D")["value"], 1)
        self.assertEqual(self.cell("w-f")["value"], .5)
        self.assertEqual(self.cell("r-w")["value"], -.25)
        z = next(z for z in self.tabs["examples"] if z["model"] == "qwen" and z["support"] == "R1" and
                 z["pair_id"] == "2" and z["contrast"] == "r-x")
        self.assertEqual((z["T_rank"], z["P_rank"], z["E_rank"], z["E_V_m"]), (0, 1, -1, -1))
        self.assertEqual(z["n_u"], 192)
        self.assertEqual(len(self.tabs["examples"]), 8*4*(len(st.ARMS)+1+len(st.COMPARISONS)))

    def test_group_draws_model_difference_and_subsets(self):
        self.assertEqual(self.cell(m="ad-qwen")["value"], 4/8)
        self.assertEqual({k for _, m, s, c, t, k in self.main if m == "ad-qwen"}, set(st.CROSS))
        weights = st.bootstrap(4, 100, 42)[1:]
        # Per-product totals for the paired model difference, not differences of marginal CIs.
        draws = (weights @ [1, 1, 2, 0])/(weights @ [3, 2, 2, 1])
        z = self.cell(m="ad-qwen")
        np.testing.assert_allclose([z["lo"], z["hi"]], np.quantile(draws, [.025, .975]))
        self.assertAlmostEqual(self.cell(name="product_equal")["value"], (1/3+.5)/4)
        self.assertEqual(self.cell(name="QS")["value"], .5)
        tiny = self.cell(name="tiny")
        den = weights @ [2, 1, 0, 0]
        used = den > 0
        self.assertEqual((tiny["n"], tiny["products"], tiny["draws"], tiny["value"]), (3, 2, used.sum(), 1/3))
        np.testing.assert_allclose([tiny["lo"], tiny["hi"]], np.quantile(weights[used, 1]/den[used], [.025, .975]))
        z = next(z for z in self.tabs["product"] if z["product"] == "A" and z["model"] == "qwen" and
                 z["support"] == "R1" and z["contrast"] == "r-x" and z["metric"] == "rank" and z["term"] == "E")
        self.assertEqual((z["n"], z["value"], z["omitted_n"], z["omitted_value"]), (3, 1/3, 5, 1/5))

    def test_changes_count_real_answers(self):
        def find(tab, **fields):
            return next(z for z in self.tabs[tab] if z["stratum"] == "all" and z["region"] == "t" and
                        z["model"] == "qwen" and z["support"] == "R1" and all(z[k] == v for k, v in fields.items()))

        z = find("answers", arm="x")
        self.assertEqual((z["V_invalid"], z["N_invalid"], z["N_correct"], z["V_tie"], z["V_changed_tie"]),
                         (1, 1, 6, 2, 1))
        for metric, added, lost in (("V_yes", 3, 0), ("N_correct", 2, 0), ("N_yes", 0, 1),
                                    ("V_invalid", 0, 1), ("N_invalid", 0, 1)):
            z = find("changes", contrast="r-x", metric=metric)
            self.assertEqual((z["n"], z["added"], z["lost"]), (8, added, lost))
        self.assertEqual(find("changes", contrast="r-h", metric="rank")["lost"], 5)
        self.assertFalse(any("w" in z["contrast"] for z in self.tabs["changes"]))

    def test_incomplete_or_malformed_grid(self):
        rows = list(cases())
        for bad in (rows[1:], rows + rows[:1], []):
            with self.assertRaises(ValueError):
                st.index(bad)
        for patch_ in (dict(arm="w"), dict(region="T"), dict(model="other"), dict(support="R3"),
                       dict(code="QS"), dict(batch="other"), dict(n_u=575), dict(n_t=0, n_u=576),
                       dict(n_t=2, n_u=512), dict(V_yes=2), dict(N_yes=1, N_invalid=1),
                       dict(N_changed_tie=1), dict(v=float("nan")), dict(n=float("inf"))):
            with self.subTest(patch_=patch_), self.assertRaises(ValueError):
                st.index([dict(rows[0], **patch_)] + rows[1:])

    def test_both_supports_and_direct_loss_required(self):
        self.assertEqual(gate("decision", "r-f")["passed"], 1)
        for term, k, field, value in (("E", "rank", "value", .04999), ("E", "rank", "lo", 0),
                                      ("T", "rank", "lo", 0), ("T", "D", "lo", 0)):
            edit = ("ad", "r-f", term, k, field, value)
            self.assertEqual(gate("decision", "r-f", [edit])["passed"], 0)
            self.assertEqual(gate("decision", "r-b", [edit])["passed"], 1)
        self.assertEqual(gate("model_diff", "r-f")["ad_higher"], 1)
        edit = ("ad-qwen", "r-f", "E", "rank", "lo", 0)
        self.assertEqual(gate("model_diff", "r-f", [edit])["ad_higher"], 0)

    def test_bounded_loss_is_separate_from_direction_specificity(self):
        self.assertEqual(gate("decision", "r-w")["passed"], 0)
        z = gate("substitute", "w")
        self.assertEqual((z["candidate"], z["specific_direction"]), (1, 1))
        norm = list(decision_data())
        for row in norm:
            if row["contrast"] == "r-n":
                row.update(value=.01, hi=.03)
        z = next(z for z in st.decisions(norm)["substitute"] if z["arm"] == "n")
        self.assertEqual((z["candidate"], z["specific_direction"]), (1, 0))
        for c, term, field, value in (("r-w", "T", "hi", .05), ("r-w", "E", "hi", .05),
                                       ("w-x", "E", "lo", 0), ("w-d", "E", "value", 0)):
            edit = ("ad", c, term, "rank", field, value)
            self.assertEqual(gate("substitute", "w", [edit])["candidate"], 0)
        # An unresolved blind control does not establish specificity.
        edit = ("ad", "r-d", "T", "D", "lo", 0)
        z = gate("substitute", "w", [edit])
        self.assertEqual((z["candidate"], z["specific_direction"]), (1, 0))
        rows = list(decision_data())
        for row in rows:
            if row["contrast"] == "r-d":
                row.update(value=.01, hi=.03)
        arms = {r["arm"]: r for r in st.decisions(rows)["substitute"] if r["model"] == "ad"}
        self.assertEqual((arms["d"]["candidate"], arms["d"]["over_d_positive"]), (1, None))
        self.assertEqual(arms["w"]["specific_direction"], 0)

    def test_audited_entrypoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            src, out = root/"summary/recipient", root/"summary/recipient-stats"
            src.mkdir(parents=True)
            st.table(src/"cases.csv", list(cases()))
            meta = dict(stage="recipient01", root=str(root), n=8, manifest=st.X_MANIFEST,
                        sha={"cases.csv": st.digest(src/"cases.csv")})
            st.write_json(src/"audit.json", meta)
            with patch.dict(st.X_GRAPH, pairs=8, products=4), patch("builtins.print"), \
                    patch.object(st, "DRAWS", 100):
                with self.assertRaises(ValueError):
                    st.run(root, src)
                with patch.dict(st.X_GRAPH, products=3), self.assertRaisesRegex(ValueError, "coverage"):
                    st.run(root, out)
                self.assertFalse(out.exists())
                st.run(root, out)
                audit = json.loads((out/"audit.json").read_text())
                self.assertEqual(audit["draws"], 100)
                self.assertEqual(audit["sha"], {p.name: st.digest(p) for p in out.glob("*.csv")})
                self.assertEqual(audit["inputs"][str(src/"cases.csv")], meta["sha"]["cases.csv"])
                self.assertEqual(len(audit["decision"]), 2*len(st.COMPARISONS))
                with self.assertRaises(ValueError):
                    st.run(root, out)
                out.rename(root/"done")
                (src/"cases.csv").write_text("altered")
                with self.assertRaisesRegex(ValueError, "source audit"):
                    st.run(root, out)


if __name__ == "__main__":
    unittest.main()
