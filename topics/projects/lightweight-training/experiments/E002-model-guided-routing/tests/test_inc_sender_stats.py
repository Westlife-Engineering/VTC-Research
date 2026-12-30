"""V1 synthetic CPU checks. No experimental files, weights or GPU."""
from hashlib import sha256
from collections import defaultdict
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_sender_stats as st


def cases():
    for i, m, s, (r, d, g, k) in product(range(8), st.MODELS, st.SUPPORTS, st.ARMS):
        peer = ("1", "2", "3", "0", "5", "5x", "6x", "7x")[i]
        view = "N"+peer if r == "O" else r+str(i)
        nt = (1, 3, 12)[i % 3]
        anchor = "R2" if sha256(f"C2-{i}".encode()).digest()[0] % 2 else "R1"
        pair = dict(pair_id=str(i), peer=peer, product="AAAABBCD"[i], camera="C1", batch=f"expand_{1+i%2}",
                    bin="tiny" if i in (0, 2, 3) else "other", code="QS" if i in (3, 5) else "other",
                    anchor=anchor, same_p=int(i < 5), n_t=nt, n_u=576-32*nt)
        score = dict(VV=3, NN=-1, OO=0, VN=1 if g == "t" else 2, VO=2,
                     NV=2 if g == "t" else 0, NO=0, OV=0, ON=0)[r+d]
        if r+d == "OV":
            if k == "kv":
                score = ([3, -2, 0, 1, 0, 1, -1, 0] if g == "t" else [1, -1, 0, -1, 0, 0, -1, 1])[i]
                if m == "ad" and g == "t" and i in (1, 2):
                    score = 1
                if m == "ad" and g == "p" and i == 7:
                    score = -1
            elif g == "t":
                score = 2 if k == "k" else -1
            if s == "R2":
                score = -score
        yes, invalid = int(score > 0), 0
        if r == "O" and g == "t":
            yes = int(i in ((1, 2, 5) if d == "V" else (0, 2, 3)))
            invalid = int(i == (3 if d == "V" else 1))
        if r+d == "VN" and g == "t" and i in (1, 3):
            yes, invalid = 0, int(i == 3)
        tie = int(r == "O" and g == "t" and i < 2)
        yield dict(pair, model=m, support=s, receiver=r, donor=d, view_id=view, region=g, kind=k,
                   m=score, yes=yes, invalid=invalid, tie=tie, changed_tie=int(tie and i == 1))


def find(rows, **fields):
    hit, = (z for z in rows if all(z[k] == v for k, v in fields.items()))
    return hit


def gates(edits=()):
    rows = []
    for m, s, k, c, t, f in product(st.MODELS, st.SUPPORTS, (*st.KINDS, "kv-v", "kv-k", "k-v"),
                                     (st.PRIMARY, st.REPEAT, "O-V"), ("T", "E"), ("W", "F", "yes")):
        z = dict(stratum="all", model=m, support=s, term=t, metric=f, contrast=c, kind=k,
                 value=.02 if f == "yes" else .05, lo=.01, hi=.1)
        if f == "W" and t == "T":
            z.update(value=.6, lo=.51, hi=.7)
        rows.append(z)
    for k, c, t, f, field, value in edits:
        find(rows, model="ad", support="R2", kind=k, contrast=c, term=t, metric=f)[field] = value
    return {z["kind"]: z for z in st.decisions(rows)["decision"] if z["model"] == "ad"}


class SenderStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tabs = st.summarize(*st.index(reversed(list(cases()))), draws=100)
        cls.main = {(z["stratum"], z["model"], z["support"], z["kind"], z["contrast"], z["term"], z["metric"]): z
                    for z in cls.tabs["main"]}

    def cell(self, k="kv", c=st.PRIMARY, f="W", t="E", m="qwen", s="R1", name="all"):
        return self.main[name, m, s, k, c, t, f]

    def test_receiver_control_and_half_ties(self):
        self.assertEqual(len(self.main), len(self.tabs["main"]))
        for t, w, wins, ties, score in (("T", 4.5, 3, 3, 2), ("P", 3.5, 2, 3, -1), ("E", 1, 1, 0, 3)):
            for f, total in (("W", w), ("win", wins), ("tie", ties), ("F", score)):
                self.assertEqual(self.cell(f=f, t=t)["value"], total/8, (t, f))
        self.assertEqual(self.cell(s="R2")["value"], -1/8)
        self.assertEqual(self.cell(c=st.REPEAT)["value"], .5)
        self.assertEqual(self.cell(c=st.NORMAL)["value"], -.5)
        self.assertEqual(self.cell(c="O-V")["value"], 5/8)
        self.assertEqual(self.cell(c="O-V", f="F")["value"], 11/8)
        self.assertEqual(self.cell("kv-v")["value"], 5/8)
        self.assertEqual(self.cell("kv-k")["value"], -3/8)
        self.assertEqual(self.cell("k-v")["value"], 1)
        self.assertEqual(self.cell("k-v", f="F")["value"], 3)
        self.assertEqual(self.cell("kv-k-v", f="F")["value"], -5/8)
        # F is a margin, not a prediction. Equal Yes totals can hide opposite changes.
        self.assertEqual(self.cell(f="yes", t="T")["value"], 0)
        self.assertEqual(self.cell(f="yes")["value"], -2/8)
        ex = find(self.tabs["examples"], pair_id="3", model="qwen", support="R1")
        self.assertEqual((ex["peer"], ex["O_view"], ex["kv_t_OV_invalid"], ex["kv_t_ON_yes"]), ("0", "N0", 1, 1))
        self.assertEqual((ex["kv_E_O.V-N_W"], ex["kv_E_O.V-N_F"], ex["a_a_VV_m"]), (1, 2, 3))

    def test_identity_swap_and_both_normal_donors(self):
        for c, t, d, common, rank in (("identity", "A", 4, 1, 1), ("swap", "T", -1, 1.5, 0),
                                     ("swap", "P", 2, 1, 1), ("bothO", "T", 2, 1, 1),
                                     ("identity-swap", "E", 3, -.5, 1), ("identity-bothO", "T", 2, 0, 0),
                                     ("bothO-swap", "E", 3, -.5, 1)):
            for f, v in (("D", d), ("C", common), ("rank", rank)):
                self.assertEqual(self.cell("a" if t == "A" else "kv", c, f, t)["value"], v)
        self.assertEqual(self.cell(c="V.V-N", f="F")["value"], 1)
        self.assertEqual(self.cell(c="N.V-N", f="F")["value"], 2)
        self.assertEqual(self.cell(c="identity-swap", f="yes_sep")["value"], 1.25)
        self.assertEqual(self.cell(c="identity-swap", f="V_yes")["value"], .25)
        self.assertEqual(self.cell(c="identity-swap", f="N_yes")["value"], -1)

    def test_raw_changes_and_invalid_answers(self):
        head = dict(stratum="all", region="t", model="qwen", support="R1", kind="kv")
        a = find(self.tabs["answers"], receiver="O", donor="N", **head)
        self.assertEqual((a["yes"], a["no"], a["invalid"], a["tie"], a["changed_tie"]), (3, 4, 1, 2, 1))
        self.assertEqual(len([z for z in self.tabs["answers"] if z["stratum"] == "all"]), 4*39)
        z = find(self.tabs["changes"], contrast=st.PRIMARY, **head)
        self.assertEqual((z["before"], z["after"], z["added"], z["removed"]), ("N", "V", 2, 2))
        self.assertEqual((z["n10"], z["n21"], z["n11"], z["n12"], z["n01"]), (1, 1, 1, 1, 1))
        self.assertEqual((z["rescued"], z["lost"]), (1, 1))
        for side, lost in (("V", 2), ("N", 8), ("rank", 8)):
            z = find(self.tabs["changes"], contrast="identity-swap", side=side, **head)
            self.assertEqual((z["before"], z["after"], z["lost"], z["rescued"]), ("identity", "swap", lost, 0))
        for z in self.tabs["changes"]:
            self.assertEqual(sum(z[f"n{i}{j}"] for i, j in product(range(3), repeat=2)), z["n"])

    def test_paired_resampling_and_model_limits(self):
        w = st.bootstrap(4, 100, 42)[1:]
        den = w @ [4, 2, 1, 1]
        for z, values in ((self.cell(), [1, .5, 0, -.5]), (self.cell(m="ad-qwen"), [1.5, 0, 0, 1]),
                          (self.cell("kv-k"), [-1, -.5, -.5, -1]), (self.cell(c="O-V"), [3, 1.5, .5, 0])):
            self.assertEqual(z["value"], sum(values)/8)
            np.testing.assert_allclose([z["lo"], z["hi"]], np.quantile((w @ values)/den, [.025, .975]))
            self.assertEqual((z["n"], z["products"], z["draws"]), (8, 4, 100))
        self.assertEqual({f for _, m, _, _, _, _, f in self.main if m == "ad-qwen"}, set(st.CROSS))
        self.assertEqual({z["term"] for z in self.tabs["model_diff"]}, {"E"})
        self.assertFalse(find(self.tabs["model_diff"], contrast=st.PRIMARY, kind="kv", metric="W")["ad_higher"])
        for name, n, value in (("tiny", 3, 1/3), ("QS", 2, .75), ("same_p", 5, .2),
                               ("changed_p", 3, 0), ("product_equal", 8, 0)):
            z = self.cell(name=name)
            self.assertEqual((z["n"], z["value"]), (n, value))
        z = find(self.tabs["product"], model="qwen", support="R1", kind="kv", contrast=st.PRIMARY,
                 term="E", metric="W", product="D")
        self.assertEqual((z["n"], z["value"], z["omitted_n"], z["omitted_value"]), (1, -.5, 7, 1.5/7))

    def test_rank_ties_are_not_half_wins(self):
        pairs, data = st.index(cases())
        raw = st.endpoints(data, sorted(pairs), "ad", "R1")
        raw["V", "N", "t", "kv"]["m"][:2] = 2
        raw["V", "V", "a", "a"]["m"][0] = -1
        scored = st.effects(raw)
        self.assertEqual(scored["kv", "swap"]["rank"][:, 0].sum(), 0)
        self.assertEqual(scored["kv", "swap"]["rank_tie"][:, 0].sum(), 2)
        self.assertEqual(scored["kv", "identity-swap"]["rank"][:, 0].sum(), 7)
        tabs = defaultdict(list)
        st.transitions(tabs, raw, scored, {"all": np.ones(8, bool)}, "ad", "R1")
        z = find(tabs["changes"], contrast="identity-swap", side="rank", region="t", kind="kv")
        self.assertEqual((z["n22"], z["n12"], z["n10"], z["lost"]), (1, 1, 6, 7))

    def test_strength_and_ad_higher_use_both_supports(self):
        main = [dict(z) for z in self.tabs["main"] if z["stratum"] == "all"]
        primary = dict(contrast=st.PRIMARY, term="E", metric="W")
        for s in st.SUPPORTS:
            find(main, model="ad-qwen", support=s, kind="kv", **primary).update(lo=.001, hi=.02)
            find(main, model="ad", support=s, kind="k-v", **primary).update(lo=-.02, hi=-.001)
        for expected in (1, 0):
            flags = st.decisions(main)
            self.assertEqual(find(flags["model_diff"], kind="kv", **primary)["ad_higher"], expected)
            z = find(flags["strength"], model="ad", metric="W")
            self.assertEqual((z["k_minus_v_lower_positive"], z["k_minus_v_upper_negative"]), (0, expected))
            find(main, model="ad-qwen", support="R2", kind="kv", **primary).update(lo=0)
            find(main, model="ad", support="R1", kind="k-v", **primary).update(hi=0)

    def test_integrity(self):
        rows = list(cases())
        self.assertEqual(len(rows), 8*4*39)
        for bad in (rows[1:], rows + rows[:1], []):
            with self.assertRaises(ValueError):
                st.index(bad)
        for edit in (dict(model="new"), dict(support="R0"), dict(receiver="O"), dict(donor="N"), dict(region="p"),
                     dict(kind="k"), dict(view_id="bad"), dict(anchor="R1"), dict(same_p=0), dict(same_p=2),
                     dict(peer="0"), dict(peer="2"), dict(n_u=0), dict(n_t=13, n_u=160), dict(invalid=1),
                     dict(changed_tie=1), dict(tie=-1), dict(m=float("nan")), dict(m=float("inf"))):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                st.index([dict(rows[0], **edit)] + rows[1:])
        for edit in (dict(peer="2"), dict(camera="C2"), dict(product="D")):
            with self.assertRaises(ValueError):
                st.index([dict(z, **edit) if z["pair_id"] == "0" else z for z in rows])
        for view in ("V0", "N0", "N2", "not-matching"):
            with self.assertRaises(ValueError):
                st.index([dict(z, view_id=view) if z["pair_id"] == "0" and z["receiver"] == "O" else z for z in rows])

    def test_gates_and_increments(self):
        for z in gates().values():
            self.assertEqual((z["passed"], z["normal_control"], z["passed_with_yes"]), (1, 1, 1))
        for edit in (("E", "W", "value", .04999), ("E", "W", "lo", 0), ("T", "W", "lo", .5),
                     ("T", "F", "lo", 0), ("E", "F", "lo", 0)):
            result = gates([("kv", st.PRIMARY, *edit)])
            self.assertFalse(any(z["passed"] for z in result.values()))
            self.assertEqual(result["k"]["standalone"], 1)
        for bad, good in (("k", "v"), ("v", "k")):
            for f in ("W", "F"):
                result = gates([("kv-"+good, st.PRIMARY, "E", f, "lo", 0)])
                self.assertEqual((result[bad]["passed"], result[good]["passed"], result["kv"]["passed"]), (0, 1, 1))
                self.assertTrue(result[bad]["standalone"])
                result = gates([(bad, st.PRIMARY, "E", f, "lo", 0)])
                self.assertFalse(result[bad]["passed"])
                self.assertTrue(result[good]["passed"])

    def test_separate_controls_and_yes_gates(self):
        for c, f, field in ((st.REPEAT, "W", "value"), (st.REPEAT, "F", "value"), ("O-V", "W", "lo")):
            z = gates([("kv", c, "E", f, field, 0)])["kv"]
            self.assertEqual((z["passed"], z["normal_control"], z["passed_with_yes"]), (1, 0, 1))
        for t, field, value in (("E", "value", .01999), ("E", "lo", 0), ("T", "value", 0)):
            z = gates([("kv", st.PRIMARY, t, "yes", field, value)])["kv"]
            self.assertEqual((z["passed"], z["normal_control"], z["passed_with_yes"]), (1, 1, 0))
        z = gates([("kv", st.PRIMARY, "T", "yes", "lo", -.1), ("kv", st.REPEAT, "E", "W", "lo", -.1)])["kv"]
        self.assertTrue(z["normal_control"] and z["passed_with_yes"])

    def test_cli_audit_and_integrity(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, out = root/"summary/sender", root/"summary/sender-stats"
            src.mkdir(parents=True)
            st.table(src/"cases.csv", list(cases()))
            meta = dict(stage="sender01", n=8, manifest=st.X_MANIFEST, sha={"cases.csv": st.digest(src/"cases.csv")})
            with patch.dict(st.EXPECTED, n=8, products=4, same_p=5, R1=3, R2=5), patch.object(st, "DRAWS", 100), \
                    patch("builtins.print"):
                with self.assertRaises(ValueError):
                    st.run(root, src)
                for bad in (dict(stage="other"), dict(manifest="other"), dict(n=7), dict(root="other")):
                    st.write_json(src/"audit.json", dict(meta, **bad))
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
                self.assertEqual((audit["peers_in_sample"], audit["cases"], len(audit["decision"])), (5, 1248, 6))
                with self.assertRaises(ValueError):
                    st.run(root, out)
                out.rename(root/"done")
                (src/"cases.csv").write_text("altered")
                with self.assertRaisesRegex(ValueError, "source audit"):
                    st.run(root, out)


if __name__ == "__main__":
    unittest.main()
