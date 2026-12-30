"""V5 readouts. Synthetic factorials and paired answers only."""
from itertools import combinations, permutations, product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_write_stats as st


def cases():
    for i, m, s, region, arm in product(range(8), st.MODELS, st.SUPPORTS, st.REGIONS, st.ARMS):
        nt = (1, 3, 12)[i % 3]
        pair = dict(pair_id=str(i), product="AAABBCCD"[i], camera="C1", batch=str(i % 2),
                    bin="tiny" if i in (0, 2, 3) else "other", code="QS" if i in (3, 5) else "other",
                    n_t=nt, n_u=576-32*nt, same_p=int(i < 6))
        affected = i < 7 if m == "ad" else i in ((0, 1, 3) if s == "R1" else (0, 3))
        a, b, c, d = map(int, arm)
        if region == "t":
            v = (1-a) if i == 7 else (b*c) if i == 3 else (a+d)*affected
        else:
            v = int(i == 6) + b*(i == 2)
        closed = region == "t" and arm == "0000"
        yield dict(pair, model=m, support=s, region=region, arm=arm, shard="synthetic", v=v, n=0,
                   V_origin="toy", N_origin="toy", V_A=0., N_A=0.,
                   V_yes=int(v > 0), N_yes=int(closed and i == 3),
                   V_invalid=int(closed and i == 3), N_invalid=int(closed and i == 2),
                   V_tie=int(closed and i <= 1), N_tie=0,
                   V_changed_tie=int(closed and i == 1), N_changed_tie=0)


def decision_data():
    for m, s, term, k in product((*st.MODELS, "ad-qwen"), st.SUPPORTS, ("E", "T"), ("rank", "D", "yes_sep")):
        if k == "D" and m == "ad-qwen":
            continue
        for c in ("1100-0000", "0011-0000", "1111-1100", "1111-0011", "early", "late", "early-late"):
            bounded = c.startswith("1111-")
            yield dict(stratum="all", model=m, support=s, contrast=c, metric=k, term=term,
                       value=.01 if bounded else .05, lo=.001, hi=.049 if bounded else .1)


def gate(table, group, edits=(), metric="rank", model="ad"):
    rows = list(decision_data())
    for m, c, t, k, field, value in edits:
        z, = [z for z in rows if (z["model"], z["contrast"], z["term"], z["metric"], z["support"])
              == (m, c, t, k, "R2")]
        z[field] = value
    return next(z for z in st.decisions(rows)[table] if z.get("model", "ad") == model and z["group"] == group
                and z.get("metric", "rank") == metric)


class WriteStatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tabs = st.summarize(*st.index(reversed(list(cases()))), draws=100)
        cls.main = {(z["stratum"], z["model"], z["support"], z["contrast"], z["term"], z["metric"]): z
                    for z in cls.tabs["main"]}

    def cell(self, c="1111-0000", t="E", k="rank", m="qwen", s="R1", name="all"):
        return self.main[name, m, s, c, t, k]

    def test_exhaustive_permutation_reference(self):
        # Independent definition over permutations of string positions.
        rng = np.random.default_rng(7)
        raw = {"".join(bits): rng.normal(size=(11, 2)) for bits in product("01", repeat=4)}
        z = st.effects(np.stack([raw[a] for a in st.ARMS], axis=-1))
        expected = np.zeros((4, 11, 2))
        for order in permutations(range(4)):
            arm = list("0000")
            for position in order:
                before = raw["".join(arm)]
                arm[position] = "1"
                expected[position] += (raw["".join(arm)]-before)/24
        for b, x in zip((8, 16, 24, 32), expected):
            np.testing.assert_allclose(z[f"phi{b}"], np.column_stack((x, x[:, 0]-x[:, 1])))
        for i, j in combinations(range(4), 2):
            # Sign-equivalent expansion over all 16 arms.
            x = sum((1 if a[i] == a[j] else -1)*v for a, v in raw.items())/4
            np.testing.assert_allclose(z[f"interaction{8*(i+1)}_{8*(j+1)}"][:, :2], x)
        np.testing.assert_allclose(z["early"]+z["late"], z["1111-0000"])
        np.testing.assert_allclose(z["early-late"], z["early"]-z["late"])
        np.testing.assert_allclose(z["1111-1100-0011+0000"], z["1111-0011"]-z["1100-0000"])
        np.testing.assert_allclose(z["1100-0011"], z["1100-0000"]-z["0011-0000"])
        self.assertEqual(len(z), 44)
        for a in ("1000", "0100", "0010", "0001"):
            complement = a.translate(str.maketrans("01", "10"))
            np.testing.assert_allclose(z[a+"-0000"][:, :2], raw[a]-raw["0000"])
            np.testing.assert_allclose(z["1111-"+complement][:, :2], raw["1111"]-raw[complement])

    def test_raw_and_paired_metrics(self):
        self.assertEqual(len(self.main), len(self.tabs["main"]))
        self.assertEqual(self.cell("0000", "T")["value"], 1/8)
        self.assertEqual(self.cell("1111", "T")["value"], 3/8)
        self.assertEqual(self.cell("1111", "P")["value"], 2/8)
        self.assertEqual(self.cell(t="T")["value"], 2/8)
        self.assertEqual(self.cell(t="P")["value"], 1/8)
        self.assertEqual(self.cell()["value"], 1/8)
        self.assertEqual(self.cell(s="R2")["value"], 0)
        for k, value in dict(D=3/8, C=3/16, V_m=3/8, N_m=0, yes_sep=2/8, V_yes=1/8, N_yes=-1/8).items():
            self.assertEqual(self.cell(k=k)["value"], value)
        self.assertEqual(self.cell("early-late")["value"], -2/8)
        self.assertEqual(self.cell("phi16")["value"], -.5/8)
        self.assertEqual(self.cell("interaction8_32", "T")["value"], -2/8)
        self.assertEqual(self.cell("interaction8_32", "T", "D")["value"], 0)
        self.assertEqual(self.cell("interaction16_24", "T")["value"], 1/8)
        self.assertEqual(self.cell("1111-1100-0011+0000")["value"], -1/8)
        self.assertEqual(self.cell("1111-1100-0011+0000", k="D")["value"], 1/8)
        self.assertEqual(len(self.tabs["examples"]), 8*4*44)
        row = next(r for r in self.tabs["examples"] if r["pair_id"] == "2" and r["support"] == "R1" and
                   r["model"] == "qwen" and r["contrast"] == "1111-0000")
        self.assertEqual((row["T_rank"], row["P_rank"], row["E_rank"], row["E_D"]), (0, 1, -1, -1))

    def test_paired_bootstrap_and_strata(self):
        weights = st.bootstrap(4, 100, 42)[1:]
        den = weights @ [3, 2, 2, 1]
        self.assertEqual({k for _, m, s, c, t, k in self.main if m == "ad-qwen"}, set(st.CROSS))
        for m, c, totals, point in (("ad-qwen", "1111-0000", [1, 1, 2, 0], 4/8),
                                    ("qwen", "early-late", [-1, 0, 0, -1], -2/8),
                                    ("ad-qwen", "phi16", [0, 0, 0, 0], 0)):
            row = self.cell(c, m=m)
            self.assertEqual(row["value"], point)
            np.testing.assert_allclose([row["lo"], row["hi"]], np.quantile((weights @ totals)/den, [.025, .975]))
        self.assertAlmostEqual(self.cell(name="product_equal")["value"], (1/3+.5-1)/4)
        self.assertEqual(self.cell(name="QS")["value"], .5)
        self.assertEqual(self.cell(name="same_p")["value"], 2/6)
        self.assertEqual(self.cell(name="changed_p")["value"], -1/2)
        tiny = self.cell(name="tiny")
        den = weights @ [2, 1, 0, 0]
        used = den > 0
        self.assertEqual((tiny["n"], tiny["products"], tiny["draws"], tiny["value"]), (3, 2, used.sum(), 1/3))
        np.testing.assert_allclose([tiny["lo"], tiny["hi"]], np.quantile(weights[used, 1]/den[used], [.025, .975]))
        row = next(z for z in self.tabs["product"] if z["product"] == "A" and z["model"] == "qwen" and
                   z["support"] == "R1" and z["contrast"] == "early-late" and z["metric"] == "rank" and z["term"] == "E")
        self.assertEqual((row["n"], row["omitted_n"]), (3, 5))
        np.testing.assert_allclose([row["value"], row["omitted_value"]], [-1/3, -1/5], rtol=1e-14)

    def test_saturation_reversal_and_invalid_answers(self):
        def find(tab, **fields):
            return next(z for z in self.tabs[tab] if z["stratum"] == "all" and z["region"] == "t" and
                        z["model"] == "qwen" and z["support"] == "R1" and all(z[k] == v for k, v in fields.items()))

        for pattern, n, delta in (("0111", 2, 0), ("0001", 1, 1), ("1010", 1, 0), ("0000", 4, 0)):
            z = find("patterns", pattern=pattern, metric="rank")
            self.assertEqual((z["count"], z["interaction"]), (n, delta))
        z = find("answers", arm="0000")
        self.assertEqual((z["V_invalid"], z["N_invalid"], z["N_correct"], z["V_tie"], z["V_changed_tie"],
                          z["rank_tie"]), (1, 1, 6, 2, 1, 7))
        for metric, added, lost in (("rank", 3, 1), ("V_yes", 3, 1), ("N_correct", 2, 0), ("N_yes", 0, 1),
                                    ("V_invalid", 0, 1), ("N_invalid", 0, 1)):
            z = find("changes", contrast="1111-0000", metric=metric)
            self.assertEqual((z["n"], z["added"], z["lost"]), (8, added, lost))

    def test_same_group_must_pass_on_both_supports(self):
        z = gate("decision", "early")
        self.assertEqual((z["passed"], z["both_sufficient"]), (1, 1))
        for k, t, field, value in (("rank", "E", "value", .04999), ("rank", "E", "lo", 0),
                                     ("D", "E", "lo", 0), ("rank", "T", "lo", 0), ("D", "T", "lo", 0),
                                     ("rank", "E", "hi", .05)):
            c = "1111-1100" if field == "hi" else "1100-0000"
            edit = ("ad", c, t, k, field, value)
            self.assertEqual(gate("decision", "early", [edit])["passed"], 0)
            late = gate("decision", "late", [edit])
            self.assertEqual((late["passed"], late["both_sufficient"]), (1, 0))

    def test_strength_and_increment_are_distinct(self):
        self.assertEqual(gate("increment", "early")["passed"], 1)
        for k, t, field in product(("rank", "D"), ("T", "E"), ("lo", "value")):
            edit = ("ad", "early-late", t, k, field, 0)
            expected = int((t, field) not in (("E", "lo"), ("T", "value")))
            self.assertEqual(gate("dominance", "early", [edit])["passed"], expected)
            self.assertEqual(gate("increment", "early", [edit])["passed"], expected)
            self.assertEqual(gate("increment", "early", [edit], metric="yes_sep")["passed"], 1)
        for c in ("early", "early-late"):
            edit = ("ad-qwen", c, "E", "rank", "lo", 0)
            self.assertEqual(gate("dominance", "early", [edit])["passed"], 1)
            self.assertEqual(gate("increment", "early", [edit])["passed"], 0)
        reverse = list(decision_data())
        for row in reverse:
            if row["contrast"] == "early-late":
                row.update(value=-.03, lo=-.06, hi=-.001)
        late = [z for z in st.decisions(reverse)["increment"] if z["group"] == "late"]
        self.assertEqual([z["passed"] for z in late], [1, 1])
        for row in reverse:
            if row["contrast"] == "late" and row["model"] == "ad-qwen":
                row["lo"] = 0
        self.assertFalse(any(z["passed"] for z in st.decisions(reverse)["increment"]))

    def test_input_grid_and_integrity(self):
        rows = list(cases())
        for bad in (rows[1:], rows + rows[:1], []):
            with self.assertRaises(ValueError):
                st.index(bad)
        for edit in (dict(arm="0"), dict(arm="0012"), dict(region="T"), dict(model="other"), dict(support="R3"),
                     dict(same_p=0), dict(same_p=2), dict(code="QS"), dict(batch="other"), dict(n_u=575),
                     dict(n_t=2, n_u=512), dict(V_yes=2), dict(N_yes=1, N_invalid=1),
                     dict(N_changed_tie=1), dict(v=float("nan")), dict(n=float("inf"))):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                st.index([dict(rows[0], **edit)] + rows[1:])

    def test_audited_entrypoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            src, out = root/"summary/write", root/"summary/write-stats"
            src.mkdir(parents=True)
            st.table(src/"cases.csv", list(cases()))
            meta = dict(stage="write01", n=8, manifest=st.X_MANIFEST, sha={"cases.csv": st.digest(src/"cases.csv")})
            st.write_json(src/"audit.json", meta)
            with patch.dict(st.X_GRAPH, pairs=8, products=4, changed=2), patch("builtins.print"), \
                    patch.object(st, "DRAWS", 100):
                with self.assertRaises(ValueError):
                    st.run(root, src)
                with patch.dict(st.X_GRAPH, changed=3), self.assertRaisesRegex(ValueError, "coverage"):
                    st.run(root, out)
                self.assertFalse(out.exists())
                st.run(root, out)
                audit = json.loads((out/"audit.json").read_text())
                self.assertEqual((audit["draws"], audit["cases"]), (100, 8*128))
                self.assertEqual(audit["sha"], {p.name: st.digest(p) for p in out.glob("*.csv")})
                self.assertEqual(audit["inputs"][str(src/"cases.csv")], meta["sha"]["cases.csv"])
                self.assertEqual(len(audit["decision"]), 4)
                with self.assertRaises(ValueError):
                    st.run(root, out)
                out.rename(root/"done")
                (src/"cases.csv").write_text("altered")
                with self.assertRaisesRegex(ValueError, "source audit"):
                    st.run(root, out)


if __name__ == "__main__":
    unittest.main()
