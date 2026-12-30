"""C4 shuffle checks using synthetic score arrays only."""
from itertools import product
import unittest

import numpy as np

from e002.inc_periphery_shuffle import run


def zeros(k=1, classes=4):
    return np.zeros((2, 2, k, 2, 2, 4, 2, classes), dtype=np.float64)


def scalar(edges, labels, score):
    """Direct per-menu/per-direction computation, without antisymmetry shortcuts."""
    effects = []
    for k, (i, j) in enumerate(edges):
        if labels[i] == labels[j]:
            continue
        for d, menu in product(range(2), repeat=2):
            a, b = (labels[i], labels[j]) if d == 0 else (labels[j], labels[i])
            wins = []
            for v, n in score[k, d, menu]:
                f = (v[a] - v[b]) - (n[a] - n[b])
                wins.append(1 if f > 0 else 0 if f < 0 else .5)
            t, rt, p, rp = wins
            effects.append((rt - t) - (rp - p))
    return len(effects) // 4, sum(effects) / len(effects) if effects else None


class ShuffleTest(unittest.TestCase):
    def setUp(self):
        self.groups = {("x", 1): {"a": 0, "b": 1, "c": 0, "d": 0}}
        self.edges = [("a", "b")]

    def test_hand_computed_wins(self):
        x = zeros(classes=8)
        # Left, base. F = [0, 2, 2, -3] gives W = [.5, 1, 1, 0], E = 1.5.
        x[0, 0, 0, 0, 0, :, 0, 0] = [0, -4, 1, 0]
        x[0, 0, 0, 0, 0, :, 1, 0] = [0, -6, -1, 3]
        # Left, shift E = .5. Right uses class 1 first, E = -1 and 2.
        x[0, 0, 0, 0, 1, :, 0, 0] = [0, 1, 0, 0]
        x[0, 0, 0, 1, 0, :, 0, 1] = [1, -100, 0, 0]
        x[0, 0, 0, 1, 1, :, 0, 1] = [-1, 1, 1, -1]
        x[1, 0] = -x[0, 0]
        x[1, 1] = x[0, 0]
        rows = run(self.groups, self.edges, x, draws=120)
        self.assertEqual([(r["model"], r["support"], r["value"]) for r in rows],
                         [("ad", "R1", .75), ("ad", "R2", 0),
                          ("qwen", "R1", -.75), ("qwen", "R2", .75)])
        self.assertEqual(rows[0] | dict(model="qwen", support="R2"), rows[3])
        self.assertEqual(rows[1]["p"], 1)
        self.assertEqual(rows[1]["ge"], rows[1]["draws"])
        self.assertTrue(0 < rows[0]["draws"] < 120)
        self.assertEqual(rows[0]["requested_draws"], 120)
        self.assertEqual(rows[0]["edges_min"], 1)
        self.assertEqual(rows[0]["edges_max"], 1)

    def test_subtract_classes_first(self):
        x = zeros()
        # Both within-side margins round to the same value in float64.
        x[:, :, 0, 0, 0, 1, :, 0] = -1e16
        x[:, :, 0, 0, 0, 1, :, 1] = [-.25, -.1]
        self.assertEqual(run(self.groups, self.edges, x, draws=10)[0]["value"], 0)

    def test_joint_shuffle_against_scalar(self):
        # d has no question. h has a question but no incident edge.
        # The initially equal a-c edge can enter the null.
        groups = {("x", 2): dict(h=3, g=0, f=2, e=2),
                  ("x", 1): dict(d=None, c=0, b=1, a=0)}
        edges = [("e", "g"), ("a", "c"), ("a", "b"), ("e", "f")]
        x = np.random.default_rng(22).integers(-2, 3, size=zeros(4).shape).astype(float)
        rows = run(groups, edges, x, draws=80, seed=77)
        rng = np.random.default_rng(77)
        first = rng.permuted(np.tile([0, 1, 0], (80, 1)), axis=1)
        second = rng.permuted(np.tile([2, 2, 0, 3], (80, 1)), axis=1)
        observed = dict(a=0, b=1, c=0, e=2, f=2, g=0, h=3)
        for row, (m, s) in zip(rows, product(range(2), repeat=2), strict=True):
            n, value = scalar(edges, observed, x[m, s])
            self.assertEqual((row["n"], row["value"]), (n, value))
            sizes, null = [], []
            for left, right in zip(first, second, strict=True):
                labels = dict(zip("abcefgh", [*left, *right], strict=True))
                size, result = scalar(edges, labels, x[m, s])
                if size:
                    sizes.append(size)
                    null.append(result)
            ge = sum(t >= value for t in null)
            self.assertEqual((row["edges_min"], row["edges_max"]), (min(sizes), max(sizes)))
            self.assertEqual((row["draws"], row["ge"]), (len(null), ge))
            self.assertEqual(row["p"], (ge + 1) / (len(null) + 1))
            self.assertEqual(row["null_mean"], np.mean(null))
            self.assertEqual((row["null_lo"], row["null_hi"]), tuple(np.quantile(null, [.025, .975])))
        self.assertEqual(rows, run(groups, edges[::-1], x[:, :, ::-1], draws=80, seed=77))

    def test_full_size_synthetic_stars(self):
        # Eighty stars have two items per class. Whichever label their
        # center receives, precisely two of three edges survive per star.
        groups, edges = {}, []
        for g in range(90):
            ids = [f"{g}-{j}" for j in range(4)]
            labels = [0, 1, 1, 0] if g < 80 else [0] * 4
            groups[g // 5, g % 5] = dict(zip(ids, labels, strict=True))
            if g < 81:
                edges.extend((ids[0], other) for other in ids[1:])
        x = zeros(len(edges), 8)
        x[:, :, :, 0, 0, 1, 0, 0] = 1
        for row in run(groups, edges, x):
            self.assertEqual(row["value"], .125)
            self.assertEqual((row["n"], row["edges_min"], row["edges_max"]), (160, 160, 160))
            self.assertEqual((row["seed"], row["draws"], row["ge"]), (42, 4000, 0))
            self.assertEqual(row["p"], 1 / 4001)

    def test_zero_valid_draws(self):
        for seed in range(30):
            row = run(self.groups, self.edges, zeros(), draws=1, seed=seed)[0]
            if not row["draws"]:
                self.assertEqual(row["ge"], 0)
                for key in ("p", "null_mean", "null_lo", "null_hi", "edges_min", "edges_max"):
                    self.assertIsNone(row[key])
                return
        self.fail("expected a permutation with no different-label edge")

    def test_invalid_groups_edges_scores(self):
        for members in (dict(a=0, b=1), dict(a=0, b=4, c=1, d=1),
                        dict(a=0, b=None, c=1, d=1), dict(a=0, b=True, c=1, d=1)):
            with self.assertRaises(ValueError):
                run({("x", 1): members}, self.edges, zeros())
        with self.assertRaises(ValueError):
            run({("x", 1): dict(a=0, b=1, c=1, d=None)}, self.edges, zeros(classes=8))
        with self.assertRaises(ValueError):
            run(self.groups | {("y", 2): dict(a=1, g=1, h=1, i=1)}, self.edges, zeros())
        groups = self.groups | {("y", 2): dict(f=1, g=1, h=1, i=1)}
        for edges in ([], [("a", "a")], [("a", "g")], [("a", "z")], [("b", "a")],
                      [("a", "c")], self.edges * 2):
            with self.assertRaises(ValueError):
                run(groups, edges, zeros(len(edges)))
        for x in (zeros(2), zeros(classes=5), zeros().astype(np.float32), zeros() + np.nan):
            with self.assertRaises(ValueError):
                run(groups, self.edges, x)
