"""R109. Small artificial assignments with direct per-row scoring."""
from copy import deepcopy
import json
import unittest

import numpy as np

import budget_shuffle as b


def row(i, branch, short, long, label=0, *, role="A", product="p", group=None):
    return dict(id=f"{product}.{role}.{i:02d}", dataset="D", product=product, role=role,
                group_id=f"{product}.{role}.{i if group is None else group:02d}", label=label,
                tiny=bool(label), branch=branch, short=float(short), long=float(long))


def fixture():
    return [row(0, "H", 5, 8, 1), row(1, "L", 6, 3),
            row(0, "H", 2, 5, role="calibration"), row(1, "L", 7, 3, role="calibration")]


def direct(items, a_order, c_order, invert):
    def score(rows, order):
        return [r["short" if (rows[j]["branch"] == "H") != invert else "long"]
                for r, j in zip(rows, order)]
    c = sorted(score(items[2:], c_order))
    cut = c[len(c)-len(c)//20-1]
    tp, fp = [int(v > cut) for v in score(items[:2], a_order)]
    return np.array([tp, tp, fp])


class TestBudgetShuffle(unittest.TestCase):
    def test_matched_draws_against_direct(self):
        data, draws = fixture(), 29
        before = deepcopy(data)
        result = b.evaluate(data, draws=draws, seed=19)
        json.dumps(result, allow_nan=False)
        self.assertEqual(data, before)
        self.assertEqual(result, b.evaluate(data[::-1], draws=draws, seed=19))
        self.assertEqual(len(result["metrics"]), 18)
        self.assertEqual(len(result["net"]), 6)
        self.assertEqual(len(result["leave_one"]), 24)
        self.assertTrue(all(r["benefit_pp"] is None for r in result["leave_one"]))
        self.assertEqual([r["cut"] for r in result["products"]], [3., 7., 7., 5.])
        self.assertEqual([r["tokens_A"] for r in result["actual"]], [264, 264, 144, 384])
        rng = np.random.Generator(np.random.PCG64(19))
        ix = np.tile([0, 1], (draws, 1))
        a, c = rng.permuted(ix, axis=1), rng.permuted(ix, axis=1)
        for invert in (False, True):
            direction = ("H_short", "L_short")[invert]
            truth = direct(data, [0, 1], [0, 1], invert)
            for case, qa, qc in [("A", a, ix), ("calibration", ix, c), ("both", a, c)]:
                def select(key):
                    return [r for r in result[key] if r["direction"] == direction and r["shuffle"] == case]
                random = np.array([direct(data, i, j, invert) for i, j in zip(qa, qc)])
                gain = (truth-random)*[1, 1, -1]
                for j, rec in enumerate(select("metrics")):
                    self.assertEqual(rec["observed"], truth[j])
                    self.assertEqual(rec["n"], 1)
                    self.assertEqual(rec["random_mean"], random[:, j].mean())
                    self.assertEqual(rec["rescue_mean"], (gain[:, j] > 0).mean())
                    self.assertEqual(rec["loss_mean"], (gain[:, j] < 0).mean())
                    self.assertAlmostEqual(rec["benefit_pp"], 100*gain[:, j].mean())
                    self.assertEqual(rec["p_true_better"], (1+(gain[:, j] <= 0).sum())/(1+draws))
                    self.assertEqual(rec["p_true_worse"], (1+(gain[:, j] >= 0).sum())/(1+draws))
                    self.assertEqual(rec["p_random_le"], (1+(random[:, j] <= truth[j]).sum())/(1+draws))
                net, = select("net")
                self.assertAlmostEqual(net["benefit_pp"], 100*gain.mean())
                self.assertAlmostEqual(net["benefit_q025_pp"], np.percentile(100*gain.mean(1), 2.5))
                self.assertEqual(net["tied_draws"], int((gain.sum(1) == 0).sum()))

    def test_mixed_vectors_and_unmovable(self):
        # Within-size exchange only. Mixed label groups do not get separated.
        records = [row(0, "H", 0, 0, 1, group=1), row(1, "L", 1, 2, group=1),
                   row(2, "L", 1, 5, group=2), row(3, "H", 3, 4, group=2),
                   row(4, "H", 4, 2, group=3)]
        truth, random, strata = b._draw(records, 257, np.random.default_rng(16))
        self.assertEqual(strata[0]["fixed_reason"], "single_group")
        self.assertEqual(strata[1]["vectors"], 2)
        self.assertGreater(strata[1]["moved_groups_mean"], 0)
        self.assertTrue(random[:, 4].all())
        self.assertTrue(np.all((random[:, :4] == truth[:4]).all(1) |
                               (random[:, :4] == ~truth[:4]).all(1)))
        changed = [dict(r, short=50., long=-200., label=1-r["label"], tiny=False) for r in records]
        copy = b._draw(changed, 257, np.random.default_rng(16))
        np.testing.assert_array_equal(random, copy[1])
        self.assertEqual(strata, copy[2])
        data = records + [row(i, "L", 1, 1, role="calibration") for i in range(3)]
        out = b.evaluate(data, draws=257)
        self.assertEqual(out["strata"][-1]["fixed_reason"], "identical_vectors")
        self.assertEqual(out, b.evaluate(list(reversed(data)), draws=257))
        for m in out["metrics"]:
            if m["shuffle"] == "calibration":
                self.assertEqual(m["tied_draws"], 257)
                self.assertEqual(m["p_random_ge"], 1.)

    def test_calibration_strict_and_empty_endpoint(self):
        for top in (1., 2.):
            data = [row(0, "H", 1, 1)]
            data += [row(i, "L", s, s, role="calibration")
                     for i, s in enumerate([0.]*18 + [1., top])]
            out = b.evaluate(data, draws=2)
            for r in out["products"]:
                self.assertEqual((r["cut"], r["fp"], r["cal_fp"]), (1., 0, int(top > 1)))
                self.assertEqual(r["cal_ties"], 1 + int(top == 1))
            self.assertTrue(all(r["benefit_pp"] is None for r in out["net"]))
            for r in out["metrics"]:
                if r["metric"] == "fpr":
                    self.assertEqual(r["benefit_pp"], 0.)
                    self.assertEqual(r["p_true_better"], 1.)
                else:
                    self.assertIsNone(r["benefit_pp"])
                    self.assertIsNone(r["p_true_worse"])
            json.dumps(out, allow_nan=False)

    def test_omitted_sign_and_counterexample(self):
        data = []
        # A high-weight product benefits from true matching, another is harmed.
        for product, n, s in (("big", 4, 1), ("small", 1, -1)):
            data.extend(row(i, "H", s, -s, 1, product=product, group=0) for i in range(n))
            data.extend(row(i+n, "L", s, -s, product=product, group=1) for i in range(n))
            data.append(row(0, "L", 0, 0, product=product, role="calibration"))
        out = b.evaluate(data, draws=257)
        for entry in out["metrics"] + out["net"]:
            if entry["shuffle"] == "calibration":
                continue
            self.assertEqual(entry["counter_omitted"], "big")
            self.assertEqual(entry["reversed_omissions"], 1)
            self.assertLess(entry["counter_benefit_pp"] * entry["benefit_pp"], 0)

    def test_exact_net_and_rejections(self):
        # +1/3 +1/6 -1/2 is a true tie.
        d, n = b._effects(np.array([1, 1, 1]), np.array([[[0,0,0],[0,0,0],[0,0,0]]]),
                          np.array([3,6,2]))[-1]
        self.assertEqual(b._tails(d, n)["tied_draws"], 1)
        # One fewer false positive adds to both recall improvements.
        d, n = b._effects(np.array([1, 1, 0]), np.array([[[0,0,0],[0,0,0],[1,0,0]]]),
                          np.array([3,6,2]))[-1]
        self.assertAlmostEqual(b._pp(d, n), 100/3)
        for key, value in [("role", "unknown"), ("id", fixture()[1]["id"]),
                           ("group_id", fixture()[2]["group_id"]), ("dataset", "missing"),
                           ("short", float("nan")), ("long", float("inf")),
                           ("label", 0), ("branch", "U")]:
            data = fixture()
            data[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                b.evaluate(data, draws=3)
        data = fixture()
        data[-1]["label"] = 1
        with self.assertRaises(ValueError):
            b.evaluate(data, draws=3)
        for kw in ({"seed": -1}, {"draws": 0}, {"draws": True}):
            with self.assertRaises(ValueError):
                b.evaluate(fixture(), **kw)


if __name__ == "__main__":
    unittest.main()
