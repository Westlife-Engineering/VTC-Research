"""R104 mathematical witnesses on artificial inputs only."""
from itertools import product
import unittest

import numpy as np

import partition_check as pc


def cells(i):
    x = 48*(i//12) + 2*(i % 12)
    return [x, x+1, x+24, x+25]


def exhaustive(cost, extra):
    """Enumerate short paths with Python scalar additions, no DP."""
    options = []
    for seq in product(range(4), repeat=len(cost)):
        if sum(seq) != extra:
            continue
        val = 0.
        for row, j in zip(cost, seq):
            val += float(row[j])
        options.append((val, seq[::-1]))
    val, rev = min(options)
    return np.array(rev[::-1]) + 1, val


class PartitionChecks(unittest.TestCase):
    def test_complete_ties(self):
        for edge in (0., 2.):
            layouts = pc.plans(np.full((144, 6), edge, np.float32), np.zeros(576, np.float32))
            self.assertEqual(list(layouts), ["dp", "shift", "uniform", "gain", "risk"])
            # Equal edges give the same decrement for every additional cluster.
            dp = np.array([4]*16 + [1]*128)
            expected = dict(dp=dp, shift=np.array([dp[i//12*12 + (i+6)%12] for i in range(144)]),
                            uniform=np.array([1 + int((i//12 + i%12)%3 == 0) for i in range(144)]),
                            gain=np.array([2]*48 + [1]*96), risk=np.array([2]*48 + [1]*96))
            for mode, v in layouts.items():
                np.testing.assert_array_equal(v.counts, expected[mode])
                np.testing.assert_array_equal(v.labels, [([0]*(5-k) + list(range(1, k))) for k in v.counts])
                self.assertEqual(v.loss, edge * (576-192)/2)
            np.testing.assert_array_equal(layouts["dp"].anchors[:24], np.arange(24))
            np.testing.assert_array_equal(layouts["risk"].anchors[:12], 2*np.arange(12))
            np.testing.assert_array_equal(layouts["risk"].members[:2], [[0, 1, 24, -1], [2, 3, 26, -1]])
            np.testing.assert_array_equal(layouts["risk"].members[12], [25, -1, -1, -1])

    def test_nearest_member_and_risk_raster(self):
        # Unit points e1, -e1, e2, e2. Single-cluster medoids tie on rows 2,3.
        # With two clusters 0100 wins over 0111, so row 1 precedes the medoid.
        d = np.tile(np.array([4, 2, 2, 2, 2, 0], np.float32), (144, 1))
        r = np.zeros(576, dtype=np.float32)
        wanted = list(range(2, 144, 3))
        r[[cells(i)[i % 4] for i in wanted]] = 1.
        out = pc.plans(d, r)
        np.testing.assert_array_equal(np.flatnonzero(out["risk"].counts == 2), wanted)
        u = out["uniform"]
        np.testing.assert_array_equal(u.labels[0], [0, 1, 0, 0])
        np.testing.assert_array_equal(u.anchors[:4], [1, 7, 13, 19])
        np.testing.assert_array_equal(u.members[0], [1, -1, -1, -1])
        np.testing.assert_array_equal(u.members[4], [0, 24, 25, -1])
        np.testing.assert_array_equal(u.members[5], [2, 3, 26, 27])
        self.assertEqual(u.loss, 96*3 + 48*4/3)
        self.assertEqual(out["dp"].loss, u.loss)
        np.testing.assert_array_equal(out["dp"].counts, [2]*48 + [1]*96)

    def test_shift_reoptimizes_local_partitions(self):
        # First four columns: two duplicated antipodal pairs, separated by row.
        # Everywhere else: a weaker, column-wise separation.
        d = np.tile(np.array([1, 0, 1, 1, 0, 1], np.float32), (144, 1))
        columns = np.arange(144) % 12
        d[columns < 4] = [0, 4, 4, 4, 4, 0]
        out = pc.plans(d, np.zeros(576))
        np.testing.assert_array_equal(out["dp"].counts, 1 + (columns < 4))
        np.testing.assert_array_equal(out["gain"].counts, out["dp"].counts)
        moved = (6 <= columns) & (columns < 10)
        np.testing.assert_array_equal(out["shift"].counts, 1 + moved)
        np.testing.assert_array_equal(out["dp"].labels[0], [0, 0, 1, 1])
        np.testing.assert_array_equal(out["shift"].labels[6], [0, 1, 0, 1])
        self.assertEqual(out["dp"].loss, 96.)
        self.assertEqual(out["shift"].loss, 48*4 + 48)

    def test_short_paths_exhaustive_and_forward_rounding(self):
        rng = np.random.default_rng(19)
        for cost in (np.zeros((5, 4)), rng.integers(0, 5, (5, 4)).astype(float),
                     np.array([[12., 11., 10., 0.], [2.**-54, 0., 0., 0.],
                               [0., 0., 0., 0.], [5., 1., 1., 0.]])):
            for extra in range(3*len(cost)+1):
                want, loss = exhaustive(cost, extra)
                got, objective = pc._allocate(cost, extra)
                self.assertEqual(objective, loss)
                np.testing.assert_array_equal(got, want)
        with self.assertRaises(ValueError):
            pc._allocate(np.zeros((5, 4)), 16)

    def test_labels_against_all_words_and_cluster_geometry(self):
        # Independent scalar objective on exactly representable edge lengths.
        rng = np.random.default_rng(42)
        d = rng.integers(0, 65, size=(144, 6)).astype(np.float32)/16
        r = rng.random(576, dtype=np.float32)
        old_d, old_r = d.copy(), r.copy()
        out = pc.plans(d, r)
        np.testing.assert_array_equal(d, old_d)
        np.testing.assert_array_equal(r, old_r)
        canonical = set()
        for word in product(range(4), repeat=4):
            alphabet = tuple(dict.fromkeys(word))
            canonical.add(tuple(alphabet.index(x) for x in word))
        self.assertEqual(len(canonical), 15)
        matrices = []
        for i, row in enumerate(d):
            a, b, c, e, f, g = map(float, row)
            D = [[0., a, b, c], [a, 0., e, f], [b, e, 0., g], [c, f, g, 0.]]
            matrices.append(D)
            best = {}
            for word in canonical:
                k = max(word)+1
                total = sum(D[x][y]*(12//word.count(word[x]))
                            for x in range(4) for y in range(x) if word[x] == word[y])
                best[k] = min(best.get(k, (float("inf"), ())), (total, word))
            for v in out.values():
                self.assertEqual(tuple(v.labels[i]), best[int(v.counts[i])][1])
        for v in out.values():
            self.assertEqual(v.anchors.shape, (192,))
            self.assertEqual(v.members.shape, (192, 4))
            np.testing.assert_array_equal(np.sort(v.members[v.members >= 0]), np.arange(576))
            self.assertTrue(np.all(np.diff(v.anchors) > 0))
            total = 0.
            for anchor, members in zip(v.anchors.tolist(), v.members.tolist()):
                i = anchor//48*12 + anchor%24//2
                positions = cells(i)
                label = v.labels[i, positions.index(anchor)]
                local = [j for j in range(4) if v.labels[i, j] == label]
                self.assertEqual(members, [positions[j] for j in local] + [-1]*(4-len(local)))
                sums = [(sum(matrices[i][j][k] for k in local), positions[j]) for j in local]
                self.assertEqual(anchor, min(sums)[1])
                total += sum(value for value, _ in sums) * (12//len(local)) / 2
            self.assertEqual(v.loss, total / 12)

    def test_invalid(self):
        d = np.zeros((144, 6), np.float32)
        r = np.zeros(576, np.float32)
        for bad_d, bad_r in ((d.astype(float), r), (d.T, r), (-d-1, r), (d+np.nan, r),
                             (d, r[:575]), (d, r+np.inf)):
            with self.assertRaises(ValueError):
                pc.plans(bad_d, bad_r)


if __name__ == "__main__":
    unittest.main()
