"""Synthetic D121 checks. Explicit individual witnesses, held-out groups and permutations."""
from collections import defaultdict
from itertools import permutations, product
import unittest
from unittest.mock import patch

import numpy as np

import joint_tail as jt
import joint_tail_core as core
from joint_tail_core import PARENT, LOW, HIGH, UNION, RULES


def expand(cal, w):
    sample = np.repeat(np.column_stack(cal), w, axis=0).tolist()
    n = len(sample)
    t = sorted(row[2] for row in sample)[n-1-n//20]
    return t, [(x, z) for x, z, y in sample if y >= t], [(x, z) for x, z, y in sample if y <= t]


def oracle(arm, rule, query):
    t, u, v = rule
    a, b, y = query
    if all(b < z for x, z in u):
        return False, (0, b)
    if all(b > z for x, z in v):
        return True, (2, b)
    if arm == LOW and all(a < x or b < z for x, z in u):
        return False, (0, b)
    if arm == UNION and all(a < x for x, z in u):
        return False, (0, b)
    if arm == HIGH and all(a > x or b > z for x, z in v):
        return True, (2, b)
    return y > t, (1, y)


class Frontier(unittest.TestCase):
    def test_different_blockers(self):
        cal = ([1, 9, 9], [9, 1, 1], [7, 7, 7])
        fit = core.fit(*cal, [[1, 1, 1]])
        result = core.apply(fit, [5, 1, 9, 0, 20], [5, 9, 1, 8, 10], [8, 7, 7, 8, 1])
        expected = {PARENT: [1, 1, 1, 1, 2], LOW: [0, 1, 1, 0, 2],
                    UNION: [1, 1, 1, 0, 2], HIGH: [2, 1, 1, 1, 2]}
        for arm, (flag, level) in result.items():
            self.assertEqual(level[0].tolist(), expected[arm])
            self.assertFalse(flag[0, 1:3].any())
            r = core.prepare(arm, *cal)
            self.assertEqual(r.table.nbytes, {PARENT: 0, LOW: 32, HIGH: 32, UNION: 8}[arm])
        self.assertNotEqual(result[LOW][0][0, 0], result[HIGH][0][0, 0])

    def test_weighted_ties_and_auc(self):
        rng = np.random.default_rng(42)
        cal = rng.integers(-5, 6, size=(3, 43))
        query = rng.integers(-6, 7, size=(3, 26))
        labels = np.arange(26) % 2 == 0
        repeat = rng.integers(0, 4, size=(17, 43))
        repeat[0] = 1
        repeat[1] = 0
        repeat[1, -1] = 1
        w = rng.integers(1, 4, size=(len(repeat), len(labels)))
        model = core.fit(*cal, repeat)
        scored = core.apply(model, *query)
        for arm in RULES:
            flag, level = scored[arm]
            auc = jt.ex.auc(query[1], query[2], level, labels, weights=w)
            for i, mult in enumerate(repeat):
                truth = expand(cal, mult)
                self.assertEqual(truth[0], model.cut[i])
                repeated = np.repeat(cal, mult, axis=1)
                request = core.prepare(arm, *repeated[:, ::-1])
                keys = []
                for j, q in enumerate(query.T):
                    pred, key = oracle(arm, truth, q)
                    self.assertEqual((pred, key[0]), (flag[i, j], level[i, j]))
                    keys.append(key)
                    self.assertEqual(core.decide(request, q[1], lambda: q[0], lambda: q[2]), (pred, key))
                pairs = [(pos, neg) for pos in np.flatnonzero(labels) for neg in np.flatnonzero(~labels)]
                wins = sum(w[i, u]*w[i, v]*(1 if keys[u] > keys[v] else .5 if keys[u] == keys[v] else 0)
                           for u, v in pairs)
                self.assertAlmostEqual(auc[i], wins/(w[i, labels].sum()*w[i, ~labels].sum()))

    def test_laziness(self):
        def fail():
            self.fail("unavailable later field")
        cal = ([1., 9.], [9., 1.], [2., 2.])
        for arm in RULES:
            r = core.prepare(arm, *cal)
            self.assertEqual(core.decide(r, 0., fail, fail), (False, (0, 0.)))
            self.assertEqual(core.decide(r, 10., fail, fail), (True, (2, 10.)))
            if arm == PARENT:
                self.assertEqual(core.decide(r, 5., fail, lambda: 3.), (True, (1, 3.)))
            else:
                a = 0. if arm == UNION else 5.
                flag, key = core.decide(r, 5., lambda: a, fail)
                self.assertEqual((flag, key), (arm == HIGH, (2 if arm == HIGH else 0, 5.)))
        for bad in ([[0, 0]], [[-1, 1]], [[2]], [[0., 1.]]):
            with self.assertRaises(ValueError):
                core.fit(*cal, bad)
        fit = core.fit(*cal, [[1, 1]])
        poison = core.apply(fit, [np.nan, np.nan], [0., 10.], [np.nan, np.nan])
        for flag, level in poison.values():
            self.assertEqual(level.tolist(), [[0, 2]])
            self.assertEqual(flag.tolist(), [[False, True]])
        with self.assertRaises(ValueError):
            core.apply(fit, [np.nan], [5.], [7.])
        with self.assertRaises(ValueError):
            core.prepare(LOW, [np.nan, 0], *cal[1:])

    def test_monotone_exact_maximality(self):
        # Every rejected low point dominates a calibration blocker, unless the parent already fired.
        cal = np.array([[1, 2, 3, 1], [3, 2, 1, 2], [0, 1, 1, 1]])
        rule = expand(cal, np.ones(4, int))
        x = np.array(list(product(range(5), repeat=2)))
        values = core.apply(core.fit(*cal, [[1]*4]), *x.T, np.ones(len(x)))
        for arm, side in ((LOW, 0), (HIGH, 2)):
            fired = values[arm][1][0] == side
            candidates = values[PARENT][1][0] == 1
            for (a, b), take, allowed in zip(x, fired, candidates):
                if take:
                    mask = (x[:, 0] <= a) & (x[:, 1] <= b) if arm == LOW else (x[:, 0] >= a) & (x[:, 1] >= b)
                    self.assertTrue(fired[mask].all())
                elif allowed:
                    if arm == LOW:
                        self.assertTrue(any(s <= a and z <= b for s, z in rule[1]))
                    else:
                        self.assertTrue(any(s >= a and z >= b for s, z in rule[2]))


class Study(unittest.TestCase):
    def test_leave_one_group(self):
        rng = np.random.default_rng(11)
        cs = rng.integers(-7, 7, size=(3, 133))
        cal = [dict(dataset="x", product="p", label=0, tiny=False, group_id=str(i//3))
               for i in range(cs.shape[1])]
        # Cross a 128-draw verification chunk boundary.
        with patch.object(jt.p, "REPS", 101), patch.object(jt.p, "BASE", 102):
            wc, groups, _ = jt.p.weights(cal, rng)
            stats = jt.normal(core.fit(*cs, wc), cs, wc, groups,
                              {arm: core.prepare(arm, *cs) for arm in RULES})
        for arm in RULES:
            expected = np.zeros(8, int)
            for members in groups.values():
                w = np.ones(len(cal), int)
                w[members] = 0
                rule = expand(cs, w)
                for i in members:
                    q = cs[:, i]
                    ok, key = oracle(arm, rule, q)
                    base = oracle(PARENT, rule, q)[0]
                    late = q[2] > rule[0]
                    expected += [key[0] == 0, key[0] == 2, ok, late, ok and not late,
                                 late and not ok, ok and not base, base and not ok]
            fields = ("low", "high", "fp", "parent", "added", "removed", "added_vs_d16", "removed_vs_d16")
            np.testing.assert_array_equal(expected, [stats[arm]["loo_"+k] for k in fields])

    def test_conditional_budget(self):
        # Two mixed size-three groups exchange two remaining slots each. A size-two
        # group with two slots and a size-three group with just one cannot participate.
        rows = [dict(group_id=k) for k in "AAABBBCCDDD"]
        base = np.array([1, 2, 1, 0, 1, 1, 1, 1, 0, 2, 1])
        stage = np.array([0, 2, 1, 0, 1, 1, 0, 0, 0, 2, 1])
        late = np.array([1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0], bool)
        y = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1], bool)
        expected, varied = jt.scheduled(rows, stage, base, late, y)
        first, second = [0, 2], [4, 5]
        draws = []
        for lhs, rhs in permutations([first, second]):
            for i, j in product(permutations(lhs), permutations(rhs)):
                sim = stage.copy()
                sim[first], sim[second] = stage[list(i)], stage[list(j)]
                draws.append((base == 1) & (np.where(sim == 1, late, sim == 2) == y))
        np.testing.assert_allclose(expected, np.mean(draws, axis=0))
        self.assertEqual(np.flatnonzero(varied).tolist(), first+second)
        with self.assertRaises(AssertionError):
            jt.scheduled(rows, np.ones_like(stage), base, late, y)

    def test_product_and_aggregation(self):
        g = np.random.default_rng(121)
        rows = [dict(dataset="toy", product="p", role="A" if i < 100 else "calibration",
                     group_id=str(i//2), label=int(i < 40), tiny=i < 20) for i in range(180)]
        ai, ci = np.arange(100), np.arange(100, 180)
        signals = {k: g.integers(0, 100, size=len(rows)).astype(float)
                   for k in ("d8", "d16", jt.am.P, jt.am.M)}
        rng = [np.random.default_rng(k) for k in (4, 5)]
        with patch.object(jt.p, "REPS", 7), patch.object(jt.p, "BASE", 8), \
                patch.object(jt.am, "DS", ("toy",)), patch.object(jt.am, "COUNTS", {"toy": (60, 40, 20)}):
            stats, flags, stages, work, tables = jt.product("toy", "p", rows, ai, ci, signals,
                                                            np.arange(len(rows)) < 100, rng)
            seen = {a: np.r_[2*v.astype(int)-1, np.zeros(len(ci), int)] for a, v in flags.items()}
            passed = jt.aggregate({"toy": {"p": stats}}, {"toy": {"p": work}}, rows, tables, seen)
        self.assertEqual(set(tables), set(jt.TABLES))
        self.assertEqual(set(passed), set(RULES))
        cs = [signals[k][ci] for k in ("d8", "d16", jt.am.P)]
        rule = expand(cs, np.ones(len(ci), int))
        for arm in RULES:
            truth = [oracle(arm, rule, [signals[k][i] for k in ("d8", "d16", jt.am.P)])[0] for i in ai]
            np.testing.assert_array_equal(flags[arm], truth)
            costs, = [r for r in tables["cost"] if r["arm"] == arm and r["size"] == "all" and r["product"] == "*"]
            self.assertEqual(costs["field8"], int((stages[PARENT] == 1).sum()))
            self.assertEqual(costs["field16"], len(ai))
            self.assertEqual(costs["field24"], costs["field_merger"])
            self.assertEqual(costs["lm_layer_rows"], 28*229*costs["calls"])
            self.assertEqual(costs["vision_layers"], 16*(len(ai)+costs["calls"]))
        self.assertEqual(set(jt.config()["parents"]), {"D95", "D96", "D112"})

    def test_union_must_be_beaten(self):
        def simulate(extra_skip, advantage):
            tables = defaultdict(list)
            cost = {}
            for a, b in jt.PAIRS:
                for metric in jt.p.LIMIT:
                    tables["pairs"].append(dict(dataset="x", candidate=a, reference=b, metric=metric,
                                                point=0., lo=0., hi=0.))
            for a in RULES:
                saved = {PARENT: 16, LOW: 25+extra_skip, UNION: 25, HIGH: 17}[a]
                cost["x", a, "timed"] = dict(n=100, calls=100-saved, exit16=saved)
                cost["x", a, "all"] = dict(n=180, calls=180-saved, net_correct=1.)
            for a, b in jt.EXTENSIONS:
                diff = cost["x", b, "timed"]["calls"]-cost["x", a, "timed"]["calls"]
                for size in ("all", "timed"):
                    tables["increment"].append(dict(dataset="x", product="*", arm=a, reference=b,
                        size=size, extra_skip=diff, net_correct=advantage if b == UNION else 1.))
            with patch.object(jt.am, "DS", ("x",)):
                return jt.admission(tables, cost)
        self.assertFalse(simulate(0, 1.)[LOW])
        self.assertFalse(simulate(1, 0.)[LOW])
        self.assertTrue(simulate(1, .5)[LOW])


if __name__ == "__main__":
    unittest.main()
