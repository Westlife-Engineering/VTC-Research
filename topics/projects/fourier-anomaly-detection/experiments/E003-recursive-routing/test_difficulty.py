"""D98 synthetic checks only. The study runner and its data are never loaded."""
from itertools import permutations, product
import unittest

import numpy as np

import difficulty as d


class TestDifficulty(unittest.TestCase):
    def test_cut_ties_and_quota(self):
        x = np.array([0., 1., 1., 1.255, 1.255, 3.])
        _, w = d.plans("PKB_p", x)
        np.testing.assert_array_equal(w["high"], [0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(w["flip"], [1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(w["low_h"], [1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(w["near_h"], [0, .5, .5, 1, 1, 0])
        x = np.array([0., .5, .5, np.nextafter(1., 0.), 1., 1.])
        r, w = d.plans("ag_r", x)
        np.testing.assert_array_equal(w["high"], [0, 0, 0, 0, 1, 1])
        np.testing.assert_array_equal(w["low_h"], [1, .5, .5, 0, 0, 0])
        np.testing.assert_array_equal(r["risk"], r["near"])
        np.testing.assert_array_equal(w["high"], w["near_h"])
        for v in (0., 2.):
            _, w = d.plans("PKB_m", np.repeat(v, 3))
            for name in ("low_h", "near_h"):
                np.testing.assert_array_equal(w[name], w["high"])
        for value in (-1., 1.1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                d.plans("ag_r", np.array([value]))

    def test_truth_table(self):
        y, a, b = np.array(list(product((False, True), repeat=3))).T
        g = d.outcome(y, a, b)
        np.testing.assert_array_equal(g, (2*y.astype(int)-1)*(b.astype(int)-a.astype(int)))
        self.assertEqual(tuple(np.count_nonzero(g == i) for i in (-1,0,1)), (2,4,2))

    def test_exchange_expectation_by_enumeration(self):
        # Equal-size groups with unequal composition and a singleton.
        groups = np.array([0,0,1,1,2,2,3])
        sizes = np.array(["tiny","normal","normal","tiny","other","other","tiny"])
        w = np.array([1.,0.,.25,.75,1.,.5,0.])
        for cond in (False, True):
            plans = []
            for seq in permutations(((0,1), (2,3), (4,5))):
                for chunks in product(*(permutations(g) for g in seq)):
                    ix = [j for pair in chunks for j in pair] + [6]
                    if not cond or np.array_equal(sizes, sizes[ix]):
                        plans.append(w[ix])
            q = d.expected(w, d.blocks(groups, sizes, cond))
            np.testing.assert_allclose(q, np.mean(plans, axis=0))
            self.assertEqual(q[6], w[6])

    def test_rank_by_loop(self):
        groups = np.array([0,0,1,2,3,4])
        sizes = np.array(["tiny","tiny","other","normal","normal","tiny"])
        g = np.array([1,-1,0,1,0,-1])
        score = np.array([2.,1.,1.,0.,0.,2.])
        masks = [np.ones(len(g),bool), sizes == "other", sizes == "normal"]
        for mask, cond in product(masks, (False,True)):
            row = d.order_counts(score, groups, sizes, g, mask, same_class=cond)
            for key in d.TARGETS:
                wins = []
                for i, j in permutations(np.flatnonzero(mask), 2):
                    if groups[i] == groups[j] or (cond and sizes[i] != sizes[j]):
                        continue
                    yes = {"anomaly": sizes[i] != "normal" and sizes[j] == "normal",
                           "disagree": g[i] != 0 and g[j] == 0,
                           "direction": g[i] > 0 and g[j] < 0,
                           "gain": g[i] > 0 and g[j] <= 0}
                    if yes[key]:
                        wins.append(.5 if score[i] == score[j] else float(score[i] > score[j]))
                self.assertEqual(row[key+"_pairs"], len(wins))
                self.assertEqual(row[key+"_ties"], wins.count(.5))
                self.assertEqual(d.auc(row)[key+"_auc"], sum(wins)/len(wins) if wins else None)

    def test_disagreement_without_direction(self):
        g = np.array([0,0,1,-1])
        row = d.order_counts(abs(g), np.arange(4), np.repeat("tiny",4), g, np.ones(4,bool))
        self.assertEqual(d.auc(row)["disagree_auc"], 1.)
        self.assertEqual(d.auc(row)["direction_auc"], .5)
        self.assertIsNone(d.auc(row)["anomaly_auc"])

    def test_prevalence_without_within_class_match(self):
        groups, g = np.arange(8), np.array([-1,-1,1,0,1,1,-1,0])
        sizes = np.array(["normal"]*4 + ["tiny"]*4)
        w = (sizes == "tiny").astype(float)
        weights = {"chosen":w, "blind":d.expected(w,d.blocks(groups,sizes,False)),
                   "within":d.expected(w,d.blocks(groups,sizes,True))}
        mask = np.ones(8,bool)
        row = d.effects(g, g < 0, groups, ~mask, mask, weights)
        diag = d.diagnostics(row)
        self.assertEqual(diag["net_over_blind"], 1.)
        self.assertEqual(diag["net_over_within"], 0.)
        self.assertGreater(d.auc(d.order_counts(w,groups,sizes,g,mask))["direction_auc"], .5)
        self.assertEqual(d.auc(d.order_counts(w,groups,sizes,g,mask,True))["direction_auc"], .5)

    def test_no_cross_product_pairs_and_omission(self):
        index = {a:i for i,a in enumerate(sorted(set(sum(d.PAIRS.values(), ()))))}
        sizes = np.array(["normal","tiny","normal"])
        sets = np.tile(np.arange(len(index)), (3,1))
        calls = np.zeros_like(sets, dtype=bool)
        calls[:,index["X_OO_8_FO"]] = True
        def sample(v):
            return d.one_product(np.arange(3), sizes, calls, sets, {"PKB_p":v}, index)
        first, second = np.array([0.,2.,0.]), np.array([12.,10.,12.])
        result = d.tables({"db":{"a":sample(first), "b":sample(second)}})
        rows = [r for r in result["ranks"] if r["size"]=="all" and r["pair"]=="LF_UB"
                and r["order"]=="risk" and r["product"]=="*"]
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["direction_pairs"],4)
        self.assertEqual(rows[0]["direction_auc"],.5)
        leave = {r["omitted"]:r for r in result["leave_one"] if r["size"]=="all"
                 and r["pair"]=="LF_UB" and r["method"]=="high"}
        self.assertEqual(leave["a"]["direction_auc"],0.)
        self.assertEqual(leave["b"]["direction_auc"],1.)
        self.assertEqual(leave["a"]["chosen_net"],-1.)
        self.assertEqual(leave["b"]["chosen_net"],1.)
        self.assertIsNone(leave["a"]["within_direction_auc"])

    def test_d95_reversed_pair(self):
        first, second = d.PAIRS["resize616_Full"]
        index = {first:1,second:0}
        row = dict(cue="PKB_p",method="high",size="normal",dataset="db",product="p",
                   pair="resize616_Full",n=6,gain=3,loss=1,both_right=1,both_wrong=1,
                   same_input=0,same_gain=0,same_loss=0)
        old = dict(dataset="db",product="p",size="normal",reference=second,candidate=first,
                   n=6,rescued=1,lost=3,both_right=1,both_wrong=1,same_input=0,
                   same_input_rescue=0,same_input_loss=0)
        self.assertEqual(d.verify_transitions([row],[old],index),1)
        with self.assertRaises(ValueError):
            d.verify_transitions([row],[dict(old,lost=1)],index)


if __name__ == "__main__":
    unittest.main()
