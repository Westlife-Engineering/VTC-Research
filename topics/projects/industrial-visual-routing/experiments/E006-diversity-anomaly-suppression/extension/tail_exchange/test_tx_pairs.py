import unittest

import numpy as np

from tx_pairs import AUDIT_DOSES, _candidate_sequences, assignments


class TestPairs(unittest.TestCase):
    def test_greedy_sequence_against_scalar_reference(self):
        anchor_risk = np.array([0., 4., 4.])
        candidate_risk = np.array([-1., 1., 1., 5., 5.])
        distance = np.abs(anchor_risk[:, None] - candidate_risk)
        anchors = np.array([[0, 1, 2], [2, 1, 0], [1, 0, 2]])
        candidates = np.array([[2, 1, 3, 4, 0], [4, 3, 2, 1, 0], [0, 1, 2, 3, 4]])
        expected = []
        for strategy in range(3):
            draws = []
            for anchor_order, candidate_order in zip(anchors, candidates):
                available = candidate_order.tolist()
                pairs = []
                for anchor in anchor_order:
                    if strategy == 0:
                        chosen = min(available, key=lambda candidate: distance[anchor, candidate])
                    elif strategy == 1:
                        chosen = max(available, key=lambda candidate: distance[anchor, candidate])
                    else:
                        chosen = available[0]
                    pairs.append(chosen)
                    available.remove(chosen)
                draws.append(pairs)
            expected.append(draws)
        np.testing.assert_array_equal(_candidate_sequences(distance, anchors, candidates), expected)

    def test_group_maxima_weighted_distance_and_outside_h(self):
        products = ["mixed"] * 7 + ["one"] * 2 + ["fixed"]
        groups = ["a", "a", "a", "b", "b", "c", "c", "a", "b", "a"]
        rows = [dict(category=p, group_id=g) for p, g in zip(products, groups)]
        h = np.array([1, 1, 0, 1, 1, 1, 1, 1, 1, 1], dtype=bool)
        u = np.array([0, 0, 0, 1, 1, 1, 1, 0, 1, 1], dtype=bool)
        risk = np.array([0., 8., np.nan, 2., 9., -5., -4., 0., 2., 0.])
        routes, diag, audit = assignments(rows, h, u, risk, 6, np.random.SeedSequence(42))

        self.assertEqual(routes.shape, (3, 4, 6, len(rows)))
        self.assertEqual(routes.dtype, np.bool_)
        for strategy, chosen in ((0, [0, 1, 3, 4, 7, 8]), (1, [0, 1, 5, 6, 7, 8])):
            expected = u.copy()
            expected[chosen] = ~expected[chosen]
            np.testing.assert_array_equal(routes[strategy], np.broadcast_to(expected, routes.shape[1:]))
        np.testing.assert_allclose(diag["distance"][0], 4 / 3)
        np.testing.assert_allclose(diag["distance"][1], 26 / 3)
        np.testing.assert_array_equal(diag["changed"], 6)
        np.testing.assert_array_equal(np.count_nonzero(routes != u, axis=-1), diag["changed"])
        self.assertEqual([row["product"] for row in audit], ["fixed", "mixed", "one"])
        self.assertEqual([row["anchor_side"] for row in audit], ["L", "L", "L"])
        self.assertEqual([row["H_groups"] for row in audit], [1, 3, 2])
        self.assertEqual([row["U_groups"] for row in audit], [1, 2, 1])
        self.assertEqual([audit[1][key] for key in AUDIT_DOSES], [4, 4, 4, 4])
        self.assertEqual([audit[0][key] for key in AUDIT_DOSES], [0, 0, 0, 0])

    def test_dose_prefixes_with_u_anchors(self):
        rows = [dict(category="x", group_id=f"g{i:02}") for i in range(24)]
        h = np.ones(24, bool)
        u = np.arange(24) < 9
        risk = np.arange(24, dtype=np.float64)
        seed = np.random.SeedSequence(42)
        routes, diag, audit = assignments(rows, h, u, risk, 31, seed)
        repeated, diagnostics, repeated_audit = assignments(rows, h, u, risk, 31, seed)
        np.testing.assert_array_equal(routes, repeated)
        np.testing.assert_array_equal(diag["distance"], diagnostics["distance"])
        self.assertEqual(audit, repeated_audit)
        self.assertEqual(audit[0]["anchor_side"], "U")
        np.testing.assert_array_equal(diag["changed"][0, :, 0], [4, 6, 10, 18])
        np.testing.assert_array_equal(np.count_nonzero(routes != u, axis=-1), diag["changed"])
        np.testing.assert_array_equal(routes.sum(-1), 9)
        changed_anchors = (routes != u)[..., u]
        np.testing.assert_array_equal(changed_anchors[0], changed_anchors[1])
        np.testing.assert_array_equal(changed_anchors[0], changed_anchors[2])
        changed = routes != u
        self.assertFalse((changed[:, :-1] & ~changed[:, 1:]).any())
        self.assertGreater(len(np.unique(routes[2, 0], axis=0)), 1)
        self.assertTrue((diag["distance"][0] < diag["distance"][1]).all())

    def test_extra_bins_and_equal_side_full_dose(self):
        rows = [dict(category="x", group_id=f"g{i}") for i in range(7)]
        h = np.array([1, 1, 1, 1, 1, 1, 0], dtype=bool)
        u = np.array([0, 0, 1, 1, 0, 1, 0], dtype=bool)
        risk = np.arange(7, dtype=np.float64)
        extra = np.array([0, 0, 0, 0, 1, 2, 0])
        routes, diag, audit = assignments(rows, h, u, risk, 5, np.random.SeedSequence(0), extra)
        np.testing.assert_array_equal(routes[..., :4].sum(-1), 2)
        np.testing.assert_array_equal(routes[..., 4:], np.broadcast_to(u[4:], routes[..., 4:].shape))
        np.testing.assert_array_equal(routes[:, -1, :, :4], np.broadcast_to(~u[:4], (3, 5, 4)))
        np.testing.assert_array_equal(diag["changed"][0, :, 0], [2, 2, 2, 4])
        self.assertEqual([row["extra"] for row in audit], [0, 1, 2])
        self.assertEqual([row["anchor_side"] for row in audit], ["L", "U", "L"])

    def test_no_swaps_have_zero_distance(self):
        rows = [dict(category="x", group_id="a"), dict(category="x", group_id="a")]
        h = np.ones(2, bool)
        risk = np.array([1., 2.])
        routes, diag, _ = assignments(rows, h, h, risk, 3, np.random.SeedSequence(7))
        self.assertTrue(routes.all())
        np.testing.assert_array_equal(diag["changed"], 0)
        np.testing.assert_array_equal(diag["distance"], 0.)
        _, _, audit = assignments(rows, ~h, ~h, risk, 3, np.random.SeedSequence(7))
        self.assertEqual(audit, [])

    def test_rejects_split_groups(self):
        rows = [dict(category="x", group_id="a"), dict(category="x", group_id="a")]
        h = np.ones(2, bool)
        risk = np.array([1., 2.])
        seed = np.random.SeedSequence(42)
        with self.assertRaisesRegex(ValueError, "U splits"):
            assignments(rows, h, np.array([True, False]), risk, 1, seed)
        with self.assertRaisesRegex(ValueError, "Extra strata split"):
            assignments(rows, h, h, risk, 1, seed, np.array([1, 2]))


if __name__ == "__main__":
    unittest.main()
