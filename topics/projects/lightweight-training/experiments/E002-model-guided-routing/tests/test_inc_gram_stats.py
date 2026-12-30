"""B9. Synthetic CPU checks for the native margin and paired seed contrasts."""
from collections import defaultdict
from itertools import product
import json
import unittest

import numpy as np

from e002 import inc_gram_stats as g


def fixture():
    pairs = {}
    for i, j in product(range(18), range(20)):
        pid = f"p{i:02d}-{j:02d}"
        pairs[pid] = dict(product=f"x{i:02d}", camera=str(j%5), batch=str(j//10),
                          bin="tiny" if j%2 else "large", code="QS" if j%3 == 0 else "x",
                          visible=dict(view_id=pid+"v"), normal=dict(view_id=pid+"n"))
    rng = np.random.default_rng(54)
    rows = []
    for s, pid, role in product(g.SUPPORTS, pairs, g.b.ROLES):
        true = "Yes" if role == "visible" else "No"
        m = int(rng.integers(-6, 6)) + 3*(role == "visible")
        margins = dict(a=m, g=m+100, d=m+int(rng.integers(-3, 3)),
                       h=m+2*(role == "visible"), e=-m)
        for a, score in margins.items():
            first = g.YES if score >= 0 else g.NO
            lib = g.NO if score == 0 else first
            if a == "g" and pid == "p00-00":
                first = lib = 123
            pred = {g.YES: "Yes", g.NO: "No"}.get(first, "")
            p = pairs[pid]
            rows.append(dict(model="qwen", support=s, arm=a, pair_id=pid, role=role, view_id=p[role]["view_id"],
                product=p["product"], camera=p["camera"], batch=p["batch"], bin=p["bin"], code=p["code"],
                m=str(score), truth=true, pred=pred, strict="" if score == 1 else pred, period=pred,
                library={g.YES: "Yes", g.NO: "No"}.get(lib, ""), first_token=str(first), library_token=str(lib),
                tie=int(score == 0), changed_tie=int(first != lib), steps=2, yes=int(pred == "Yes"),
                invalid=int(pred == ""), correct=int(pred == true)))
    rng.shuffle(rows)
    return pairs, rows


def independent_hit(design, answers, arm, w):
    """Expand copied products, refit on normal donors, and score held-out positives."""
    count = 0
    for batch in ("0", "1"):
        for j in np.flatnonzero(w):
            donors, held = [], []
            for i, pid in enumerate(design.ids):
                k = design.group[i]
                if design.batch[i] != batch or not w[k]:
                    continue
                if k == j:
                    held.append(float(answers["R1", arm, pid, "visible"]["m"]))
                else:
                    donors.extend([float(answers["R1", arm, pid, "normal"]["m"])]*w[k])
            threshold = sorted(donors, reverse=True)[len(donors)//10]
            count += w[j]*sum(x > threshold for x in held)
    return count/len(design.ids)


class GramStats(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs, cls.rows = fixture()

    def test_join(self):
        self.assertEqual(len(g.index(self.rows, self.pairs)), 7200)
        for change in (dict(view_id="-"), dict(code="-"), dict(model="ad"), dict(m="nan"),
                       dict(pred="invalid"), dict(support="R3"), dict(truth="-"), dict(first_token=-1, pred="Yes")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                g.index([dict(self.rows[0], **change)] + self.rows[1:], self.pairs)
        for rows in (self.rows[1:], self.rows[:-1]+self.rows[:1]):
            with self.assertRaises(ValueError):
                g.index(rows, self.pairs)

    def test_paired_seed_intervals_and_fixed_gate(self):
        design = g.b.Design(self.pairs, draws=12)
        answers = g.index(self.rows, self.pairs)
        tabs, outcome = g.analyze(design, answers)
        json.dumps(outcome, allow_nan=False)
        self.assertEqual(len(tabs["decision"]), 8)
        self.assertEqual(len(tabs["cases"]), 3600)
        self.assertEqual(len(tabs["product"]), 180)
        self.assertEqual(len(tabs["folds"]), 720)
        self.assertEqual(len(tabs["answers"]), 20)
        main = {z["arm"]: z for z in tabs["main"] if z["support"] == "R1"}
        self.assertEqual(main["g"]["fixed_m_fp10"], 360)
        self.assertEqual(main["g"][g.HIT], main["a"][g.HIT])
        self.assertEqual(main["g"][g.FP], main["a"][g.FP])
        self.assertEqual(main["g"]["N_invalid"], 1)
        self.assertEqual(main["g"]["V_invalid"], 1)
        for z in tabs["flips"]:
            self.assertEqual(z["after"] - z["before"], z["added"] - z["lost"])
        self.assertTrue(any(z["metric"] == "N_correct" and z["lost"] for z in tabs["flips"]))
        self.assertTrue(any(z["metric"] == "QS__batch_m_hit10" for z in tabs["strata"]))
        dist = [sum(sign*independent_hit(design, answers, arm, w)
                    for arm, sign in zip("ghde", (.5, .5, -.5, -.5))) for w in design.weights]
        delta, = [z for z in tabs["paired"] if z["arm"] == "full" and z["reference"] == "diag"
                  and z["metric"] == g.HIT and z["support"] == "R1"]
        np.testing.assert_allclose([delta["contrast"], delta["lo"], delta["hi"]],
            [dist[0], *np.quantile(dist[1:], [.025, .975])], atol=1e-14)
        self.assertEqual(delta["draws"], 12)

    def test_gate_boundaries(self):
        rows = {}
        for s, (a, ref), k in product(g.SUPPORTS, g.DIRECT+[("full", "diag")], (g.AUC, g.HIT, g.FP)):
            change = ({g.HIT: -.02, g.AUC: -.01, g.FP: 0} if ref == "a"
                      else {g.HIT: .03, g.AUC: .01, g.FP: 0})[k]
            rows[s, a, ref, k] = dict(support=s, arm=a, reference=ref, metric=k, contrast=change,
                                      lo=.001, hi=.1, draws=4000)

        def check():
            return g.screen(defaultdict(list, paired=list(rows.values())))

        self.assertEqual(check()["choice"], "diag")
        self.assertFalse(check()["retain_full"])
        rows["R2", "e", "a", g.FP]["contrast"] = 1/360
        self.assertEqual(check()["choice"], "full")
        rows["R1", "g", "d", g.HIT]["contrast"] = .029
        rows["R2", "h", "e", g.AUC]["contrast"] = .009
        self.assertFalse(check()["retain_full"])  # cannot mix qualifying metrics
        rows["R2", "h", "e", g.AUC]["contrast"] = .01
        rows["R2", "full", "diag", g.AUC]["lo"] = 0.
        self.assertEqual(check()["choice"], "full_only_unresolved")
        for k, value in ((g.FP, 1/360), (g.HIT, -.021), (g.AUC, -.011)):
            old = rows["R2", "h", "a", k]["contrast"]
            rows["R2", "h", "a", k]["contrast"] = value
            self.assertFalse(check()["followup_hypothesis"])
            rows["R2", "h", "a", k]["contrast"] = old
