"""C4 synthetic arrays only. No model, data files or run directories are read."""
import unittest

import numpy as np

from e002 import inc_periphery_shuffle, inc_periphery_stats as stats
from e002.inc_fuse_stats import bootstrap


def fixture(location=False):
    groups, edges, meta, labels = {}, [], {}, {}
    c = 4 if location else 8
    for p in ("A", "B", "C"):
        block = groups[p, "cam"] = {}
        for j, (code, q) in enumerate(zip(("X", "QS", "QS", "Z"), ("tl", "tl", "bl", ""))):
            i = p+str(j)
            meta[i] = dict(product=p, camera="cam", batch="b", bin="tiny" if j != 2 else "big",
                           code=code, quadrant=q, n_t=1+(j == 1))
            labels[i] = block[i] = ((0, 0, 1, None) if location else (0, 1, 1, 2))[j]
        local = [(0, 1), (0, 2), (1, 2)] if p == "A" else [(0, 2)]
        if not location and p == "A":
            local.append((0, 3))
        edges.extend((p+str(i), p+str(j)) for i, j in local)
    shape = (2, 2, len(edges), 2, 2, 5, 2)
    scores = np.zeros(shape+(c+1,))
    scores[..., -1] = 99  # NONE is never a specific option, even when highest.
    actual = np.full(shape, c, dtype=int)
    actual[..., 0] = -1
    for k, edge in enumerate(edges):
        for d, i in enumerate(edge):
            scores[0, :, k, d, :, 2, 0, labels[i]] = 1
            actual[0, :, k, d, :, 2, 0] = labels[i]
    return groups, edges, scores, actual, meta


def permutation(data, p=.05):
    """Scalar check of E(W), independent of vectorized endpoint functions."""
    groups, edges, scores, _, _ = data
    labels = {i: a for block in groups.values() for i, a in block.items()}
    rows = []
    for m, model in enumerate(stats.MODELS):
        for s, support in enumerate(stats.SUPPORTS):
            outcomes = []
            for k, (i, j) in enumerate(edges):
                if labels[i] == labels[j]:
                    continue
                for d, (a, b) in enumerate(((labels[i], labels[j]), (labels[j], labels[i]))):
                    for u in (0, 1):
                        w = []
                        for v, n in scores[m, s, k, d, u, 1:]:
                            f = (v[a]-v[b])-(n[a]-n[b])
                            w.append(1 if f > 0 else .5 if f == 0 else 0)
                        outcomes.append((w[1]-w[0])-(w[3]-w[2]))
            rows.append(dict(model=model, support=support, value=sum(outcomes)/len(outcomes),
                             n=len(outcomes)//4, p=p))
    return rows


def summarize(data, draws=40):
    return stats.summarize(*data, permutation(data), draws=draws)


def find(rows, **where):
    row, = [r for r in rows if all(r[k] == v for k, v in where.items())]
    return row


def cell(tabs, metric, term="E", model="ad", support="R1", stratum="all"):
    return find(tabs["main"], metric=metric, term=term, model=model, support=support, stratum=stratum)


class PeripheryStatsTest(unittest.TestCase):
    def test_both_directions_ties_none_and_answer_denominators(self):
        data = fixture()
        tabs = summarize(data)
        self.assertEqual(cell(tabs, "W")["n"], 5)
        for metric, expected in dict(W=.5, F=1, V_m=1, N_m=0, V_win=.5, N_win=0,
                                     V_first=1, F_first=1, V_other=1, F_other=1,
                                     both_W=1, both_V_correct=1, V_correct=1, N_correct=0).items():
            self.assertEqual(cell(tabs, metric)["value"], expected)
        self.assertEqual(cell(tabs, "W", "a")["value"], .5)
        self.assertEqual(cell(tabs, "V_invalid", "t")["value"], 1)
        self.assertFalse(any(z["model"] == "ad-qwen" and z["metric"] == "F" for z in tabs["main"]))
        self.assertEqual(cell(tabs, "W", model="ad-qwen")["lo"], .5)
        self.assertEqual([z["main"] for z in tabs["decision"]], [1, 0])
        self.assertEqual([z["practical"] for z in tabs["decision"]], [1, 0])
        self.assertEqual(tabs["decision"][0]["ad_stronger"], 1)
        self.assertEqual(len(tabs["examples"]), 4*5*2*2*5)
        row = find(tabs["changes"], stratum="all", metric="V_correct", model="ad",
                   support="R1", term="T", menu="both")
        self.assertEqual((row["n"], row["before_wrong"], row["added"], row["lost"]), (20, 20, 20, 0))
        for key, n in dict(no_qs=1, same_windows=4, same_bin=2, same_quadrant=1,
                           same_quadrant_bin=1).items():
            self.assertEqual(cell(tabs, "W", stratum=key)["n"], n)

    def test_pair_means_then_equal_products_and_shared_intervals(self):
        data = fixture()
        scores = data[2]
        scores[0, :, 1:] = scores[1, :, 1:]
        tabs = summarize(data)
        self.assertEqual(cell(tabs, "W")["value"], .5/5)
        # Product A is a 3-edge star. A0 has effect .5/3, A1 has .5.
        pair = find(tabs["pairs"], pair_id="A0", model="ad", support="R1", term="E")
        self.assertEqual(pair["degree"], 3)
        self.assertEqual(pair["W"], .5/3)
        row = cell(tabs, "W", stratum="pair_product_equal")
        self.assertEqual(row["n"], 8)
        self.assertAlmostEqual(row["value"], (.5/3+.5)/4/3)
        prod = find(tabs["product"], model="ad", support="R1", metric="W", term="E", product="A")
        self.assertEqual(prod["omitted_value"], 0)
        w = bootstrap(3, 40, 42)[1:]
        lo, hi = np.quantile(.5*w[:, 0]/(w @ [3, 1, 1]), (.025, .975))
        for model in ("ad", "ad-qwen"):
            z = cell(tabs, "W", model=model)
            self.assertEqual((z["lo"], z["hi"]), (lo, hi))

    def test_location_and_menu_gate(self):
        data = fixture(location=True)
        # One support on shift loses the contrast through the placebo arm.
        data[2][0, 1, :, :, 1, 4] = data[2][0, 1, :, :, 1, 2]
        tabs = summarize(data)
        self.assertEqual(cell(tabs, "W")["n"], 4)
        self.assertEqual(cell(tabs, "W", stratum="same_type")["n"], 1)
        self.assertEqual(cell(tabs, "W", support="R2")["value"], .25)
        self.assertEqual(cell(tabs, "W_shift", support="R2")["value"], 0)
        self.assertEqual(cell(tabs, "both_W", support="R2")["value"], 1)
        self.assertEqual(tabs["decision"][0]["main"], 0)
        self.assertEqual(tabs["decision"][0]["E_shift_point"], 0)
        self.assertEqual(tabs["decision"][0]["practical"], 1)

    def test_normal_only_and_losses(self):
        data = fixture()
        scores, answers = data[2:4]
        scores[..., 1, :] = -scores[..., 0, :]
        scores[..., 0, :] = 0
        answers[0, 1, 0, 0, 0, 2, 1] = -1
        tabs = summarize(data)
        self.assertEqual(cell(tabs, "N_m")["value"], -1)
        self.assertEqual(cell(tabs, "F")["value"], 1)
        self.assertEqual(cell(tabs, "N_win")["value"], -.5)
        row = tabs["decision"][0]
        self.assertEqual((row["main"], row["E_V_m_point"], row["practical"], row["T_N_floor"]), (0, 0, 0, 0))
        changes = find(tabs["changes"], metric="N_correct", term="T", model="ad", stratum="all",
                       support="R2", menu="base")
        self.assertEqual((changes["lost"], changes["before"]), (1, 10))

    def test_random_scalar_match_and_permutation_audit(self):
        data = fixture()
        scores = data[2]
        scores[:] = np.random.default_rng(11).integers(-2, 3, scores.shape)
        tabs = summarize(data)
        rows = permutation(data)
        for row in rows:
            z = cell(tabs, "W", model=row["model"], support=row["support"])
            self.assertEqual(z["value"], row["value"])
        for broken in (rows[:3], rows+[rows[0]], *([dict(rows[0], **change), *rows[1:]] for change in
                       (dict(n=6), dict(value=3), dict(p=0), dict(ge=1, draws=40, requested_draws=40, seed=42)))):
            with self.assertRaises(ValueError):
                stats.decisions(tabs["main"], broken, 40, 42)

    def test_gate_boundaries_and_support_pairing(self):
        data = fixture()
        main = summarize(data)["main"]
        rows = permutation(data)
        cell({"main": main}, "W", support="R2")["value"] = .05
        rows[1]["value"] = .05
        cell({"main": main}, "V_correct", support="R2")["value"] = .02
        cell({"main": main}, "N_correct", "T")["value"] = -.02
        z = stats.decisions(main, rows, 40, 42)[0]
        self.assertTrue(z["main"] and z["practical"])
        rows[1]["p"] = .05001
        cell({"main": main}, "W", term="T", model="ad-qwen", support="R2")["lo"] = 0
        cell({"main": main}, "V_correct", support="R2")["lo"] = 0
        z = stats.decisions(main, rows, 40, 42)[0]
        self.assertEqual((z["main"], z["practical"], z["ad_stronger"]), (0, 0, 0))

    def test_shuffle_matches_independent_scalar_with_ties(self):
        for location in (True, False):
            data = fixture(location)
            groups, edges, scores, _, _ = data
            scores[:] = np.random.default_rng(91).integers(-2, 3, scores.shape)
            # With this cancellation, subtracting N from V first would lose a half tie.
            scores[0, 0, 1, 0, 0, 2, :, :2] = [[-1.e16, -1], [-1.e16, 0]]
            rows = inc_periphery_shuffle.run(groups, edges, scores[..., 1:, :, :-1], draws=64)
            tabs = stats.summarize(*data, rows, draws=64)
            for z in permutation(data):
                r = cell(tabs, "W", model=z["model"], support=z["support"])
                self.assertEqual(r["value"], z["value"])

    def test_bad_inputs(self):
        groups, edges, scores, actual, meta = fixture()
        with self.assertRaises(ValueError):
            stats.design(groups, edges[:-1]+[edges[0]], scores, actual, meta)
        with self.assertRaises(ValueError):
            stats.design(groups, edges, scores, actual-1, meta)
        scores.flat[0] = np.nan
        with self.assertRaises(ValueError):
            stats.design(groups, edges, scores, actual, meta)
