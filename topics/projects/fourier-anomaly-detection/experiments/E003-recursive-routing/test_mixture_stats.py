"""Synthetic TA07-like requests only. No study, timing or device access."""
import unittest

import numpy as np

import mixture_stats as m
import paired


H, L = m.DYNAMIC


def fixture(vary=False):
    rows, data = [], {}
    for i in range(8):
        sid = str(i)
        ds = "MVTec" if i < 4 else "VisA"
        # The first two images share a group but route to different branches.
        rows.append(dict(id=sid, dataset=ds, role="A", sha256=str(i)*64, product="x",
                         group_id=str(max(1, i)), label=0, tiny=False))
        b = "HL"[i % 2]
        action = "X_OO_8_FO" if b == "H" else "X_RO_2_FO"
        data[sid] = {}
        for j in (0, 1):
            for a in m.ARMS:
                k = 72 if a in (m.SHORT, "b109_"+b+"_short") else 192
                ms = 100 if k == 192 else 80 if a == m.SHORT else 90
                if vary:
                    ms += (i+2)*(1+j) + (i % 3 if a == H else 0)
                data[sid][j, a] = dict(id=sid, role="A", sha256=str(i)*64, pass_id=j, arm=a,
                    ms=float(ms), start_ns=80, end_ns=80+ms*10**6, branch=b, k=k, steps=k,
                    action=action, tracks={action: k}, signals=dict(pool=float(b == "H"), cut=1.),
                    selected=list(range(k)), position_hash=f"{k:064x}", yes=-1., no=-1.-k, score=float(k))
    return rows, data


def one(records, **fields):
    r, = (r for r in records if all(r[k] == v for k, v in fields.items()))
    return r


def cost(out, a=H, b=m.LONG, mode="all", branch="*", ds="mixed"):
    return one(out["cost"], dataset=ds, candidate=a, reference=b, branch=branch, filter=mode)


class Mixture(unittest.TestCase):
    def test_counterfactual_and_deletion(self):
        rows, data = fixture()
        out = m.evaluate(rows[::-1], data, set())
        self.assertEqual(tuple(out), m.TABLES)
        self.assertEqual([len(out[k]) for k in m.TABLES], [24, 24, 4])
        for table in out.values():
            self.assertTrue(all(list(r) == list(table[0]) for r in table))
        for a, short, long in ((H, "H", "L"), (L, "L", "H")):
            r = cost(out, a)
            self.assertEqual((r["observations"], r["images"], r["groups"], r["n_short"]), (16, 8, 7, 8))
            self.assertEqual((r["mean_delta_point"], r["matched_p50_point"]), (-5., -5.))
            self.assertEqual((r["ratio_p50_point"], r["ratio_p95_point"]), (.95, 1.))
            self.assertEqual(cost(out, a, branch=short)["mean_delta_point"], -10.)
            self.assertEqual(cost(out, a, branch=long)["mean_delta_point"], 0.)
            self.assertEqual(cost(out, a, "splice")["mean_delta_point"], 5.)
            self.assertEqual(cost(out, a, "splice", branch=short)["ratio_p50_point"], 90/80)
            self.assertEqual(cost(out, a, "splice", branch=long)["ratio_p50_point"], 1.)
            for b, valid, hits, lo, hi in (("*", 7, 4, .9, 1.), ("mixed", 1, 1, .95, .95),
                                          (short, 3, 0, 1., 1.), (long, 3, 3, .9, .9)):
                d = one(out["deletion"], dataset="mixed", candidate=a, deleted_branch=b)
                self.assertEqual((d["deletions"], d["valid"], d["le_095"], d["gt_095"], d["flips"]),
                                 (valid, valid, hits, valid-hits, valid-hits))
                self.assertEqual((d["ratio_p50_min"], d["ratio_p50_max"]), (lo, hi))
            z = one(out["mixture"], arm=a)
            self.assertEqual((z["left_ms"], z["right_ms"], z["left_branch"], z["right_branch"]),
                             (90., 100., short, long))
            self.assertEqual(z["short_p95_minus_long_p05"], -10.)
        z = one(out["mixture"], arm=m.LONG)
        self.assertEqual((z["left_tied_H"], z["left_tied_L"], z["short_p95"], z["long_p05"]), (8, 8, 80, 100))

    def test_expanded_group_draws(self):
        rows, data = fixture(vary=True)
        out = m.evaluate(rows, data, set())
        # Rebuild paired.latency's two strata, and expand whole images before
        # computing each marginal quantile and the same-request difference.
        rng = np.random.default_rng(42)
        weights = [paired.weights(part, rng, timing=True)[0][:2001] for part in (rows[:4], rows[4:])]
        w = np.hstack(weights)
        np.testing.assert_array_equal(w[:, 0], w[:, 1])
        x, y = (np.array([data[r["id"]][j, a]["ms"] for r in rows for j in (0, 1)])
                for a in (H, m.LONG))
        estimates = []
        for draw in w:
            ix = np.repeat(np.arange(len(x)), draw.repeat(2))
            dx = x[ix] - y[ix]
            ratios = np.percentile(x[ix], [50, 95])/np.percentile(y[ix], [50, 95])
            estimates.append([dx.mean(), np.median(dx), *ratios])
        r = cost(out)
        for key, v in zip(("mean_delta", "matched_p50", "ratio_p50", "ratio_p95"), np.array(estimates).T):
            self.assertEqual(r[key+"_valid"], 2000)
            np.testing.assert_allclose([r[key+"_"+k] for k in ("point", "lo", "hi")],
                                       [v[0], *np.percentile(v[1:], [2.5, 97.5])])

    def test_masks_and_missing_support(self):
        rows, data = fixture()
        flags = {("0", 0, H), ("2", 1, m.LONG), ("3", 0, m.SHORT), ("4", 1, L)}
        out = m.evaluate(rows, data, flags)
        self.assertEqual(cost(out)["observations"], 16)
        for mode, n in (("pass_clean", 6), ("image_clean", 4)):
            r = cost(out, mode=mode)
            self.assertEqual((r["n_H"], r["n_L"], r["n_short"], r["observations"]), (n, 8, n, n+8))
            self.assertAlmostEqual(r["mean_delta_point"], -10*n/(n+8))
            self.assertIsNone(r["ratio_p50_valid"])
        empty = m.evaluate(rows, data, {(i, 0, m.LONG) for i in data})
        self.assertEqual(cost(empty, mode="pass_clean")["observations"], 8)
        r = cost(empty, mode="image_clean")
        self.assertEqual(r["observations"], 0)
        for key in ("mean_delta_point", "ratio_p50_point", "ratio_p95_point", "matched_p50_point"):
            self.assertIsNone(r[key])

    def test_drift(self):
        for updates in (dict(ms=2.), dict(k=192), dict(branch="L"), dict(role="scale"),
                        dict(pass_id=0), dict(selected=list(range(1, 73))),
                        dict(score=90., no=-91.), dict(position_hash="x"*64)):
            rows, data = fixture()
            data["0"][1, H].update(updates)
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                m.evaluate(rows, data, set())
        rows, data = fixture()
        with self.assertRaises(ValueError):
            m.evaluate(rows, data, {("0", 0, "unknown")})


if __name__ == "__main__":
    unittest.main()
