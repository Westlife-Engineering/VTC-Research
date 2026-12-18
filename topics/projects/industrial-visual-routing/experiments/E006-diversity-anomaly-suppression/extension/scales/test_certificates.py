import unittest

import numpy as np

import certificates as c


class CertificatesTest(unittest.TestCase):
    def setUp(self):
        self.anomaly = np.zeros(c.CELLS, dtype=c.F32)
        self.cosine = np.zeros(c.NEIGHBOR.shape, dtype=c.F32)

    def edge(self, source, target, cosine):
        direction, = np.flatnonzero(c.NEIGHBOR[source] == target)
        self.cosine[source, direction] = cosine

    def test_directed_edge_ratio_and_linear_first_step(self):
        self.anomaly[:2] = 0.25, 0.75
        self.edge(0, 1, 0.5)
        self.edge(1, 0, 0.25)

        row = c.summarize_image(self.anomaly, self.cosine)

        self.assertEqual((row["ideal_witness_source"], row["ideal_witness_target"]), (0, 1))
        self.assertEqual(row["fp32_positive_edges"], 2)
        self.assertEqual(row["beta_ideal_boundary"], 6)
        self.assertEqual(row["beta_f32"], 6)
        self.assertEqual(row["linear_f32"], 6 * (c.BUDGET - 1))
        self.assertEqual(row["beta_previous_f32_edge_misses"], 1)
        for step in range(1, c.BUDGET):
            beta = c.F32(row["linear_f32"] * (step / (c.BUDGET - 1)))
            self.assertGreaterEqual(beta * c.F32(0.125), c.F32(0.75))

    def test_graph_checks_all_small_prefixes(self):
        active = (0, 1, 24, 25)
        self.anomaly[list(active)] = [0.125, 0.8, 0.35, 0.22]
        for source, target in zip(active, active[1:] + active[:1]):
            self.edge(source, target, 0.65)
        row = c.summarize_image(self.anomaly, self.cosine)
        graph = np.zeros((4, 4), dtype=c.F32)
        for j, source in enumerate(active):
            for i, target in enumerate(active):
                d = np.flatnonzero(c.NEIGHBOR[source] == target)
                if len(d):
                    graph[j, i] = self.anomaly[source] * self.cosine[source, d[0]]
        for subset in range(1, (1 << len(active)) - 1):
            selected = np.array([bool(subset & (1 << j)) for j in range(len(active))])
            cover = graph[selected].max(axis=0)
            for i in np.flatnonzero(~selected & (cover > 0)):
                self.assertGreaterEqual(c.F32(row["beta_f32"]) * cover[i], self.anomaly[active[i]])

    def test_zero_cover_is_vacuous_even_with_anomaly(self):
        self.anomaly[:2] = 0.3, 0.7
        self.edge(0, 1, -0.5)
        self.edge(1, 0, 0)

        row = c.summarize_image(self.anomaly, self.cosine)

        self.assertEqual(row["ideal_positive_edges"], 0)
        self.assertEqual(row["beta_f32"], 0)
        self.assertEqual(row["linear_f32"], 0)
        self.assertIsNone(row["ideal_witness_target"])

    def test_positive_ideal_edge_can_underflow_to_zero(self):
        self.anomaly[:2] = np.finfo(c.F32).smallest_subnormal, 0.5
        self.edge(0, 1, 0.25)

        row = c.summarize_image(self.anomaly, self.cosine)

        self.assertEqual(row["ideal_positive_edges"], 1)
        self.assertEqual(row["cover_underflow_edges"], 1)
        self.assertGreater(row["beta_ideal_boundary"], c.MAX_BETA)
        self.assertEqual(row["beta_f32"], 0)

    def test_no_finite_fixed_or_linear_coefficient(self):
        self.anomaly[:2] = [np.finfo(c.F32).smallest_subnormal, 0.5]
        self.edge(0, 1, 1)

        row = c.summarize_image(self.anomaly, self.cosine)

        self.assertIsNone(row["beta_f32"])
        self.assertIsNone(row["linear_f32"])
        self.assertEqual(row["fp32_positive_edges"], 1)

    def test_linear_can_be_unavailable_when_fixed_is_finite(self):
        self.anomaly[:2] = [np.ldexp(1.0, -120), 2]
        self.edge(0, 1, 1)

        row = c.summarize_image(self.anomaly, self.cosine)

        self.assertEqual(row["beta_f32"], np.ldexp(1.0, 121))
        self.assertIsNone(row["linear_f32"])

    def test_subnormal_required_coefficient_in_linear_schedule(self):
        tiny = np.finfo(c.F32).smallest_subnormal
        self.anomaly[:2] = [2, tiny]
        self.edge(0, 1, 1.00001)

        row = c.summarize_image(self.anomaly, self.cosine)

        self.assertEqual(row["beta_f32"], tiny)
        self.assertEqual(c._linear_first(row["linear_f32"]), tiny)

    def test_lambda_is_strict_and_does_not_require_internal_order(self):
        self.anomaly[:] = 0.25
        self.anomaly[:c.BUDGET] = 0.5
        row = c.summarize_image(self.anomaly, self.cosine)
        self.assertEqual(row["an_gap"], 0.25)
        self.assertEqual(row["lambda_strict_upper"], 8)
        self.assertEqual(8 * 0.5, 8 * 0.25 + 2)
        self.assertGreater(9 * 0.5, 9 * 0.25 + 2)
        self.assertEqual(c._level_count(np.array([8.0]), "lambda_strict_upper", 8), 0)
        self.anomaly[c.BUDGET] = 0.5
        self.assertEqual(c._lambda_bound(self.anomaly), (0.0, None))

    def test_outward_lambda_bound_when_division_rounds_down(self):
        from fractions import Fraction

        self.anomaly[:c.BUDGET] = 0.5
        self.anomaly[c.BUDGET:] = c.F32(0.2)
        _, upper = c._lambda_bound(self.anomaly)
        gap = Fraction(float(self.anomaly[0])) - Fraction(float(self.anomaly[-1]))
        self.assertGreaterEqual(Fraction(upper), Fraction(2) / gap)
        self.assertLess(Fraction(np.nextafter(upper, 0.0)), Fraction(2) / gap)

    def test_group_denominators_include_ties(self):
        self.anomaly[:c.BUDGET] = 0.5
        first = c.summarize_image(self.anomaly, self.cosine)
        self.anomaly[c.BUDGET] = 0.5
        tied = c.summarize_image(self.anomaly, self.cosine)
        key = dict(dataset="VisA", phase="test", category="pcb1")
        rows = [dict(**key, gold=0, micro=0, **first), dict(**key, gold=1, micro=1, **tied)]

        groups, levels = c.summarize_groups(rows)

        summary = next(row for row in groups if row["dataset"] == row["population"] == "all")
        self.assertEqual((summary["images"], summary["an_ties"]), (2, 1))
        self.assertEqual((summary["fp32_no_positive_cover"], summary["lambda_strict_upper_finite"]),
                         (2, 1))
        level = next(row for row in levels if row["dataset"] == row["population"] == "all"
                     and row["bound"] == "lambda_strict_upper" and row["level"] == 8)
        self.assertEqual(level["fraction"], 0.5)

    def test_reject_bad_border_and_unexpected_dtype(self):
        self.cosine[~c.VALID] = 0.125
        with self.assertRaises(ValueError):
            c.summarize_image(self.anomaly, self.cosine)
        self.cosine.fill(0)
        with self.assertRaises(ValueError):
            c.summarize_image(self.anomaly.astype(np.float64), self.cosine)


if __name__ == "__main__":
    unittest.main()
