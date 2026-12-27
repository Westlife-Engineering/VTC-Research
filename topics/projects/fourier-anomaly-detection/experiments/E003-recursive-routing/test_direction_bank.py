"""CPU synthetic checks for D71, after the explicit --build step."""
from itertools import combinations
import json
import unittest

import numpy as np
import torch

import direction_bank as db


def exhaustive(x, cells, keep):
    """Independent unrestricted all-row order and feature-space subtraction."""
    x = x.astype(np.float64)
    scores = (x @ x.T).astype(np.float32)
    dist = np.float32(1)-np.clip(scores, -1., 1.)
    owner = np.arange(len(x))//cells
    dist[owner[:, None] == owner[None, :]] = np.inf
    full = np.argsort(dist, axis=-1, kind="stable")[:, :10]
    dist[:, ~np.isin(owner, keep)] = np.inf
    chosen = np.argsort(dist, axis=-1, kind="stable")[:, :10]

    def v(a):
        z = x-x[a].mean(1)
        bad = np.linalg.norm(z, axis=-1) < 1.e-8
        z[bad] = x[bad]
        return z/np.linalg.norm(z, axis=-1, keepdims=True)

    return chosen, 1.-(v(full)*v(chosen)).sum(1)


def synthetic(n, cells, dim):
    rng = torch.Generator().manual_seed(71)
    return torch.nn.functional.normalize(torch.randn(n*cells, dim, generator=rng))


class TestDirection(unittest.TestCase):
    def test_every_removal(self):
        n, c = 6, 16
        x = synthetic(n, c, 11)
        g = db.Geometry(x, c)
        np.testing.assert_array_equal(g.g, g.g.T)
        raw = x.numpy()
        for s in (list(range(n)), [1, 2, 4, 5], [2, 3, 0]):
            chosen, base, trial = g.evaluate(s, trial=True)
            ids, expect = exhaustive(raw, c, s)
            np.testing.assert_array_equal(chosen, ids)
            np.testing.assert_allclose(base, expect, atol=2.e-13, rtol=0.)
            for j in s:
                _, e = exhaustive(raw, c, [i for i in s if i != j])
                np.testing.assert_allclose(trial[:, j], e, atol=2.e-13, rtol=0.)

    def test_reverse_and_slot_bound(self):
        n, c = 6, 12
        x = synthetic(n, c, 23)
        g = db.Geometry(x, c)
        order, steps = g.reverse(3)
        self.assertEqual((order, steps), g.reverse(3))
        s = list(range(n))
        for row in steps:
            losses = [exhaustive(x.numpy(), c, [i for i in s if i != j])[1].sum() for j in s]
            self.assertEqual(s, row["active"])
            np.testing.assert_allclose(losses, row["costs"], atol=1.e-11, rtol=0.)
            self.assertEqual(row["removed"], s.pop(int(np.argmin(losses))))
        self.assertEqual(order[:3], s)
        ids = g.order[:3]
        actual = g.metrics(ids)
        upper = max(g.metrics(list(group))["retained"] for group in combinations(range(n), 3))
        self.assertEqual(actual["retained"], upper)
        self.assertLessEqual(actual["same_rank"], upper)
        json.dumps([actual, steps], allow_nan=False)

    def test_ties_and_fallback(self):
        # Every original image has 10 duplicates of q. Deleting its first proxy can
        # require all ten replacements. No subset should perturb the direction.
        x = torch.tensor([[1., 0.]]).repeat(50, 1)
        g = db.Geometry(x, 10)
        self.assertEqual(g.order, [0, 1, 2, 3, 4])
        self.assertEqual(g.votes.tolist(), [400, 100, 0, 0, 0])
        order, rows = g.reverse(2)
        self.assertEqual(order, [3, 4, 2, 1, 0])
        self.assertEqual([r["removed"] for r in rows], [0, 1, 2])
        actual = g.metrics(order[:2])
        self.assertEqual(actual["retained"], 0)
        self.assertEqual(actual["mean_error"], 0.)
        self.assertEqual(actual["unchanged"], 50)
        # Full subtraction is zero, reduced subtraction is nonzero.
        x[20:] = torch.tensor([0., 1.])
        g = db.Geometry(x, 10)
        ids, err, _ = g.evaluate([2, 3])
        all_ids, direct = exhaustive(x.numpy(), 10, [2, 3])
        np.testing.assert_array_equal(ids, all_ids)
        np.testing.assert_allclose(err, direct, atol=1.e-13)
        self.assertAlmostEqual(err[0], 1.-2.**-.5)

    def test_same_identity_overlap_different_loss(self):
        # Query (1,0), ten equal-distance rows, alternating transverse signs.
        # Replacing the first positive by a new positive or negative retains 9/10.
        c = 10
        x = torch.tensor([[-1., 0.]]).repeat(5*c, 1)
        x[0] = torch.tensor([1., 0.])
        u = torch.nn.functional.normalize(torch.tensor([[1., .01]]))[0]
        neg = u*torch.tensor([1., -1.])
        x[10] = u
        x[20:29] = torch.stack([neg, u, neg, u, neg, u, neg, u, neg])
        x[30], x[40] = u, neg
        g = db.Geometry(x, c)
        full = set(g.lists[0, :10])
        for s, high in (([2, 3], False), ([2, 4], True)):
            chosen, error, _ = g.evaluate(s)
            self.assertEqual(len(full & set(chosen[0])), 9)
            self.assertEqual(bool(error[0] > .9), high)
            np.testing.assert_allclose(error, exhaustive(x.numpy(), c, s)[1], atol=1.e-8)

    def test_reject(self):
        unit = synthetic(3, 12, 6)
        for bad in (unit[:12], unit[1:], unit.double(), unit*2, unit*float("nan"), unit*0.):
            with self.assertRaises(ValueError):
                db.Geometry(bad, 12)
        g = db.Geometry(unit, 12)
        for ids in ([0], [1, 1], [0, 3], [1, -1], [True, False]):
            with self.assertRaises(ValueError):
                g.evaluate(ids)
        with self.assertRaises(ValueError):
            g.evaluate([0, 1], trial=True)
        with self.assertRaises(ValueError):
            g.reverse(1)


if __name__ == "__main__":
    unittest.main()
