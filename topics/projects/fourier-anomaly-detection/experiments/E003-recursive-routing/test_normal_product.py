"""D136. Synthetic rosters and a direct expansion of the paired group draws."""
from copy import deepcopy
from fractions import Fraction
import json
import unittest

import numpy as np

import normal_product as npd
import paired


def sample(name, j, kind, r, x, p, *, ds="D", group=None, timed=False):
    role = "calibration" if kind == "cal" else "A"
    prefix = f"{ds}/{name}/{role}/"
    return dict(dataset=ds, product=name, role=role, id=prefix+f"{j:03d}",
                group_id=prefix+f"{j if group is None else group:03d}", label=int(kind in ("tiny", "other")),
                tiny=kind == "tiny", r=float(r), x=float(x), p=float(p), timed=timed)


def cal(name, overlap, ds="D"):
    r = {38, 39} if overlap != "empty" else set()
    x = {"empty": set(), "same": r, "one": {37, 39}, "apart": {36, 37}}[overlap]
    return [sample(name, i, "cal", 3*(i in r), 3*(i in x), 3*(i == 35),
                   ds=ds, group=max(1, i)) for i in range(40)]


def select(out, table, **filters):
    hit, = (row for row in out[table] if all(row[k] == v for k, v in filters.items()))
    return hit


class NormalProduct(unittest.TestCase):
    def test_product_only_choices_and_discordance(self):
        rows = cal("a", "same")+cal("b", "one")+cal("c", "empty")+cal("d", "apart")+[
            sample("a", 0, "tiny", 0, 1, 0, timed=True),
            sample("a", 1, "tiny", 1, 0, 1),
            sample("a", 2, "normal", 1, 0, 1),
            sample("a", 3, "other", 0, 1, 1, timed=True),
            sample("b", 0, "normal", 0, 0, 0),
            sample("c", 0, "normal", 0, 1, 0),
            sample("d", 0, "tiny", 1, 1, 0)]
        out = npd.analyze(rows, reps=31)
        self.assertEqual(tuple(out), npd.TABLES)
        self.assertEqual(out, npd.analyze(rows[::-1], reps=31))
        json.dumps(out, allow_nan=False)
        for table in out.values():
            self.assertTrue(all(list(r) == list(table[0]) for r in table))
        for name, expected in zip("abcd", ((2, 2, 1, 1, 4), (1, 3, 1/3, 2, 3),
                                            (0, 0, 0, 3, 1), (0, 4, 0, 4, 2)), strict=True):
            r = select(out, "products", product=name)
            self.assertEqual((r["intersection"], r["union"], r["jaccard"], r["forward_rank"], r["reverse_rank"]),
                             expected)
        a = select(out, "products", product="a")
        self.assertEqual((a["rx_disagree"], a["rx_tiny_disagree"], a["rx_normal_disagree"]), (4, 2, 1))
        chosen = select(out, "allocation", arm="forward")
        self.assertEqual((chosen["mask"], chosen["names"], chosen["saved_A"], chosen["saved_timed"]),
                         (1, '["a"]', 4, 2))
        self.assertEqual(select(out, "allocation", arm="reverse")["mask"], 4)
        for metric, n, saved, lost, gap in (("tiny_recall", 3, 1, 1, 0), ("recall", 4, 2, 1, 25.),
                                             ("fpr", 3, 1, 0, -100/3)):
            r = select(out, "pairs", candidate="forward", reference="r", metric=metric)
            self.assertEqual((r["n"], r["rescued"], r["lost"]), (n, saved, lost))
            self.assertAlmostEqual(r["point"], gap)
        diff = select(out, "pairs", candidate="forward", reference="reverse", metric="fpr")
        self.assertEqual((diff["rescued"], diff["lost"]), (2, 0))
        q = select(out, "random", candidate="forward")
        self.assertEqual((q["n"], q["correct"], q["expected_correct"], q["point"]), (7, 6, 4.25, 25.))
        self.assertEqual((q["expected_num"], q["delta_num"], q["delta_den"]), (17, 7, 28))
        changed = deepcopy(rows)
        for r in changed:
            if r["role"] == "A":
                r["r"], r["x"] = 88., -99.
            r["p"] = -1.
        new = npd.analyze(changed, reps=31)
        self.assertEqual(new["allocation"], out["allocation"])
        for a, b in zip(new["products"], out["products"], strict=True):
            for key in (k for k in a if k.startswith(("forward_", "reverse_"))):
                self.assertEqual(a[key], b[key])

    def test_quotas_empty_and_exact_ties(self):
        rows = []
        for ds, m in (("VisA", 12), ("MVTec", 15)):
            for i in range(m):
                name = f"p{i:02d}"
                rows.extend([sample(name, 0, kind, 1., 1., 1., ds=ds) for kind in ("normal", "cal")])
        out = npd.analyze(rows, reps=7)
        for name, k in (("VisA", 3), ("MVTec", 4)):
            for policy in npd.POLICIES:
                a = select(out, "allocation", dataset=name, arm=policy)
                self.assertEqual((a["k"], a["mask"]), (k, (1 << k)-1))
                for p in out["products"]:
                    if p["dataset"] == name:
                        self.assertEqual(p["union"], 0)
                        self.assertEqual(p[policy+"_frequency"], float(p["bit"] < k))
            t = select(out, "quality", dataset=name, arm="x", metric="tiny_recall")
            self.assertEqual((t["point"], t["lo"], t["valid"]), (None, None, 0))
        big = 10**16
        ranks = npd._ranks([([big-1, 1], [big, 2]), ([big, 2], [big+1, 4])])
        np.testing.assert_array_equal(ranks["forward"], [[2, 1], [1, 2]])
        np.testing.assert_array_equal(ranks["reverse"], [[1, 1], [2, 2]])

    def test_full_paired_expansion(self):
        sides = [
            ([sample("a", 0, "tiny", 1, 0, 0), sample("a", 1, "normal", 0, 1, 1)], cal("a", "apart")),
            ([sample("z", 0, "tiny", 0, 1, 1), sample("z", 1, "tiny", 1, 0, 1, group=0),
              sample("z", 2, "tiny", 1, 1, 0), sample("z", 3, "normal", 1, 0, 0)], cal("z", "same"))]
        out = npd.analyze([r for a, c in sides for r in a+c])
        ra, rc = [np.random.default_rng(s) for s in np.random.SeedSequence(42).spawn(2)]
        w = [(paired.weights(a, ra)[0][:paired.BASE], paired.weights(c, rc)[0][:paired.BASE]) for a, c in sides]
        np.testing.assert_array_equal(w[1][0][:, 0], w[1][0][:, 1])
        values, selected = [], []
        for draw in range(paired.BASE):
            ratios, query = [], []
            for i, ((a, c), (wa, wc)) in enumerate(zip(sides, w, strict=True)):
                normal = [r for n, r in zip(wc[draw], c) for _ in range(n)]
                rank = len(normal)-len(normal)//20
                cuts = [sorted(r[k] for r in normal)[rank-1] for k in ("r", "x", "p")]
                left = {j for j, r in enumerate(normal) if r["r"] > cuts[0]}
                right = {j for j, r in enumerate(normal) if r["x"] > cuts[1]}
                ratios.append(Fraction(len(left & right), len(left | right) or 1))
                for n, r in zip(wa[draw], a):
                    calls = [int(r[k] > cut) for k, cut in zip(("r", "x", "p"), cuts)]
                    query.extend([(i, r["label"], *calls)]*int(n))
            choice = ratios.index(max(ratios))
            selected.append(choice)
            saved = lost = correct = positive = 0
            # The two uniformly chosen one-product subsets are equally likely.
            alternatives = [0, 0]
            for i, y, r, x, p in query:
                call = x if i == choice else r
                saved += y and call and not p
                lost += y and p and not call
                positive += y
                correct += call == y
                for h in (0, 1):
                    alternatives[h] += (x if i == h else r) == y
            values.append((100*(saved-lost)/positive, saved, lost, 100*(correct-sum(alternatives)/2)/len(query)))
        self.assertTrue(0 < sum(selected[1:]) < 2000)
        z = select(out, "products", product="z")
        self.assertEqual(z["forward_draws"], sum(selected[1:]))
        self.assertEqual(z["forward_frequency"], sum(selected[1:])/2000)
        diff = select(out, "pairs", candidate="forward", reference="p", metric="recall")
        base = select(out, "random", candidate="forward")
        for v, row, prefix in zip(np.array(values).T, (diff, diff, diff, base), ("", "rescued_", "lost_", ""),
                                  strict=True):
            self.assertEqual(row["valid"], 2000)
            point = row[prefix.rstrip("_") or "point"]
            np.testing.assert_allclose([point, row[prefix+"lo"], row[prefix+"hi"]],
                                       [v[0], *np.percentile(v[1:], [2.5, 97.5])], atol=1e-12)

    def test_rejects_unpaired_or_invalid_rows(self):
        a, c = [sample("p", 0, k, 0., 0., 0.) for k in ("normal", "cal")]
        for bad in (dict(x=float("nan")), dict(r=None), dict(group_id=c["group_id"]), dict(tiny=True),
                    dict(role="other"), dict(timed=1), dict(id=c["id"])):
            with self.assertRaises(ValueError):
                npd.analyze([c, dict(a, **bad)], reps=2)
        for rows in ([], [a], [c], [a, dict(c, timed=True)], [a, dict(c, label=1)],
                     [a, c, dict(a, id="other", timed=True)]):
            with self.assertRaises(ValueError):
                npd.analyze(rows, reps=2)


if __name__ == "__main__":
    unittest.main()
