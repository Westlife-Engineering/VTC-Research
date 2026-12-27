"""CPU-only R25 synthetic checks. No data, model, or other selector imports."""

import json
import unittest

import numpy as np

import mass


MODES = ("mass", "max", "count", "frozen")


def oracle(a, gram, k, mode):
    """Repartition from the whole prefix, using Python tuple comparison."""
    order = [int(a.argmax())]
    dmat = np.float32(1) - np.clip(gram, -1, 1)
    previous = None
    info = dict(first_score=float(a[order[0]]), last_score=None, last_mass=None,
                last_distance=None, last_owner=None, last_size=None,
                reassignments=0, split_steps=0, nonmax_steps=0)
    while len(order) < k:
        ids = np.setdiff1d(np.arange(a.size), order, assume_unique=True)
        centers = np.array(order[:2] if mode == "frozen" else order)
        owners = centers[np.argmin(dmat[centers], axis=0)]
        d = np.min(dmat[order], axis=0)
        if previous is not None:
            info["reassignments"] += int(np.count_nonzero(previous[ids] != owners[ids]))
        previous = owners
        candidates = []
        for owner in np.unique(owners[ids]):
            group = ids[owners[ids] == owner]
            i = int(group[d[group].argmax()])
            total = float(np.sum(d[group], dtype=np.float64))
            far = float(d[i])
            size = len(group)
            score = {"max": far, "mass": total, "count": size, "frozen": total}[mode]
            candidates.append((score, far, -i, int(owner), size, total))
        score, far, neg_id, owner, size, total = max(candidates)
        info["split_steps"] += int(len(candidates) > 1)
        info["nonmax_steps"] += int(-neg_id != ids[d[ids].argmax()])
        info.update(last_score=score, last_distance=far, last_mass=total,
                    last_owner=owner, last_size=size)
        order.append(-neg_id)
    return np.array(order, dtype=np.int64), info


def pure_d(a, g, k):
    """No groups, just largest nearest distance as in R12 diverse."""
    order = [int(a.argmax())]
    while len(order) < k:
        d = (np.float32(1) - np.clip(g[order], -1, 1)).min(axis=0)
        d[order] = -1
        order.append(int(d.argmax()))
    return order


def antipodes(xs):
    """First two rows are antipodal. Remaining unit vectors have given x."""
    z = np.zeros((2 + len(xs), 1 + len(xs)), dtype=np.float64)
    z[:, 0] = [1, -1, *xs]
    z[2:, 1:] = np.diag(np.sqrt(1 - np.square(xs)))
    return np.ones(len(z), dtype=np.float32), (z @ z.T).astype(np.float32)


class MassTest(unittest.TestCase):
    def check(self, a, g, k, mode):
        expected, info = oracle(a, g, k, mode)
        got, stats = mass.select(a, g, k, mode, inspect=True)
        self.assertEqual(got.dtype, np.int64)
        self.assertEqual(len(set(got)), k)
        np.testing.assert_array_equal(expected, got)
        self.assertEqual(stats, info)
        json.dumps(stats, allow_nan=False)
        plain, empty = mass.select(a, g, k, mode)
        np.testing.assert_array_equal(got, plain)
        self.assertEqual(empty, {})
        if mode == "max":
            np.testing.assert_array_equal(got, pure_d(a, g, k))
            self.assertEqual(stats["nonmax_steps"], 0)
        return got.tolist(), stats

    def test_single_and_empty_groups(self):
        for n in (1, 2, 17):
            a = np.zeros(n, dtype=np.float32)
            for v in (-1., 0., 1.):
                g = np.full((n, n), v, np.float32)
                for mode in MODES:
                    self.check(a, g, 1, mode)
                    order, info = self.check(a, g, n, mode)
                    self.assertEqual(order, list(range(n)))
                    self.assertEqual(info["split_steps"], 0)
                    self.assertEqual(info["reassignments"], 0)

    def test_isolated_point_and_repeated_rows(self):
        z = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0]] + [[-.6, 0, .8]] * 4,
                     dtype=np.float32)
        a, g = np.ones(7, dtype=np.float32), z @ z.T
        for mode in MODES:
            order, _ = self.check(a, g, 7, mode)
            self.assertEqual(order[:3], [0, 1, 2 if mode == "max" else 3])
        # More rows but little remaining distance. Count alone picks the cluster.
        a, g = antipodes([0, -.875, -.875, -.875])
        for mode in MODES:
            order, _ = self.check(a, g, 3, mode)
            self.assertEqual(order[2], 3 if mode == "count" else 2)

    def test_frozen_reassignment_and_earliest_center(self):
        # Row 2 is equidistant from centers 1 and 0. It belongs to 1, selected first.
        z = np.array([[-1, 0, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0],
                      [.4, .7, np.sqrt(.35), 0], [.4, .7, np.sqrt(.35), 0],
                      [.6, 0, 0, .8], [-.2, 0, np.sqrt(.96), 0]], np.float32)
        a, g = np.eye(7, dtype=np.float32)[1], z @ z.T
        for mode in ("frozen", "mass"):
            prefix, info = self.check(a, g, 3, mode)
            self.assertEqual(prefix, [1, 0, 2])
            self.assertEqual((info["last_owner"], info["last_size"]), (1, 4))
        dynamic, d = self.check(a, g, 4, "mass")
        frozen, f = self.check(a, g, 4, "frozen")
        self.assertEqual(dynamic, [1, 0, 2, 6])
        self.assertEqual(frozen, [1, 0, 2, 5])
        self.assertEqual((d["reassignments"], f["reassignments"]), (3, 1))
        self.assertEqual((f["last_owner"], f["last_size"]), (1, 3))

    def test_group_ties_and_double_sum(self):
        a, g = antipodes([.5, .5, -.25, -.75])
        for mode in MODES:
            order, _ = self.check(a, g, 3, mode)
            self.assertEqual(order[-1], 4)  # Equal count and mass, farther row wins.
        a, g = antipodes([-.5, .5])
        for mode in MODES:
            order, _ = self.check(a, g, 3, mode)
            self.assertEqual(order[-1], 2)  # Candidate id, not center id.
        a, g = antipodes([.5, .5, -.5, -.5, -1 + 2**-24])
        for mode in ("mass", "frozen"):
            order, info = self.check(a, g, 3, mode)
            self.assertEqual(order[-1], 4)
            self.assertEqual(info["last_score"], 1 + 2**-24)
            self.assertEqual(np.float32(info["last_score"]), 1)

    def test_clipping_and_rounded_distance(self):
        a = np.ones(5, np.float32)
        g = np.eye(5, dtype=np.float32)
        g[0, 1:] = g[1:, 0] = [2**-26, 0, -1.002, 1.003]
        for mode in MODES:
            order, _ = self.check(a, g, 5, mode)
            self.assertEqual(order, [0, 3, 1, 2, 4])

    def test_discrete_strided_all_budgets(self):
        rng = np.random.default_rng(42)
        for n in (3, 8, 15):
            a = rng.integers(0, 9, n).astype(np.float32)[::-1]
            a /= 4
            g = rng.integers(-4, 5, (n, n)).astype(np.float32)[::-1, ::-1]
            g /= 4  # Also tests the selected-row convention on nonsymmetric inputs.
            a.flags.writeable = g.flags.writeable = False
            for mode in MODES:
                full, _ = self.check(a, g, n, mode)
                for k in range(1, n):
                    short, _ = self.check(a, g, k, mode)
                    self.assertEqual(short, full[:k])

    def test_real_shape_synthetic_vectors(self):
        rng = np.random.default_rng(314159)
        z = rng.normal(size=(576 + 33, 64)).astype(np.float32)
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        g = z[:576] @ z[:576].T
        a = np.float32(1) - np.clip((z[:576] @ z[576:].T).max(axis=1), -1, 1)
        orders = {}
        for mode in MODES:
            orders[mode], _ = self.check(a, g, 192, mode)
            short, _ = self.check(a, g, np.int64(72), mode)
            self.assertEqual(short, orders[mode][:72])
        self.assertEqual(orders["mass"][:3], orders["frozen"][:3])
        self.assertEqual(mass.native()._name, str(mass.SO))

    def test_invalid(self):
        a, g = antipodes([.5, -.25])
        for x, y in ((a[None], g), (a, g.ravel()), (a, g[1:]), (a.astype(float), g),
                     (a, g.astype(float)), (a[:0], g[:0, :0]),
                     (np.zeros(577, np.float32), np.eye(577, dtype=np.float32))):
            with self.assertRaises(ValueError):
                mass.select(x, y, 1, "max")
        for value in (-.1, 2.1, np.nan, np.inf, -np.inf):
            x = a.copy()
            x[-1] = value
            with self.assertRaises(ValueError):
                mass.select(x, g, 1, "mass")
        for value in (np.inf, -np.inf, np.nan):
            y = g.copy()
            y[-1, -1] = value
            with self.assertRaises(ValueError):
                mass.select(a, y, 1, "count")
        for k in (-1, 0, 5, 1.5, True, np.bool_(False)):
            with self.assertRaises((ValueError, TypeError)):
                mass.select(a, g, k, "mass")
        with self.assertRaises(ValueError):
            mass.select(a, g, 1, "unknown")


if __name__ == "__main__":
    unittest.main()
