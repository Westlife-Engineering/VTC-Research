"""CPU checks for the E006 fixed-budget DPP routes."""

import json
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.linalg import solve_triangular

from extension.challengers.dpp_routes import (
    BUDGET, CELLS, E006_QUESTION, _greedy, question_relevance, select,
)


def full_case():
    rng = np.random.default_rng(4382)
    vectors = rng.normal(size=(CELLS, 641)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors, vectors @ vectors.T, rng.random(CELLS, dtype=np.float32)


def determinant_oracle(geometry, weights, budget):
    """Enumerate every next principal minor directly for a small case."""
    kernel = geometry * np.outer(weights, weights)
    chosen = []
    for _ in range(budget):
        best, score = None, -np.inf
        for item in range(len(weights)):
            if item in chosen:
                continue
            subset = chosen + [item]
            sign, logdet = np.linalg.slogdet(kernel[np.ix_(subset, subset)])
            if sign > 0 and logdet > score:
                best, score = item, logdet
        if best is None:
            raise AssertionError("use a nonsingular reference fixture")
        chosen.append(best)
    return np.array(chosen)


def factored_oracle(gram, relevance, budget):
    """Rebuild a weighted principal Cholesky factor at every full-size step."""
    wide = gram.astype(np.float64)
    scales = np.sqrt(np.diagonal(wide))
    cosine = (wide + wide.T) / (2 * np.outer(scales, scales))
    np.fill_diagonal(cosine, 1)
    r = np.ones(len(gram))
    if relevance is not None:
        scores = relevance.astype(np.float64)
        r = (scores - scores.min()) / np.ptp(scores)
    kernel = cosine * np.outer(r, r)
    chosen, remaining = [], list(range(len(gram)))
    for _ in range(budget):
        marginal = kernel[remaining, remaining].copy()
        if chosen:
            factor = np.linalg.cholesky(kernel[np.ix_(chosen, chosen)])
            v = solve_triangular(factor, kernel[np.ix_(chosen, remaining)], lower=True,
                                 check_finite=False)
            marginal -= np.sum(v ** 2, axis=0)
        chosen.append(remaining.pop(int(np.argmax(marginal))))
    return np.array(chosen)


class DPPTests(unittest.TestCase):
    def test_small_problem_agrees_with_direct_principal_determinants(self):
        rng = np.random.default_rng(37)
        points = rng.standard_normal((17, 23))
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        cosine = points @ points.T
        np.fill_diagonal(cosine, 1)
        for weights in (np.ones(17), rng.uniform(.15, 1., size=17)):
            with self.subTest(weighted=bool(np.ptp(weights))):
                order, trace = _greedy(cosine, weights, 10)
                np.testing.assert_array_equal(order, determinant_oracle(cosine, weights, 10))
                self.assertEqual(trace["fallback_steps"], 0)

    def test_full_orders_match_independent_cholesky_and_shared_e002_formula(self):
        import torch
        from shared.routing import dpporder

        vectors, similarity, ap = full_case()
        question = (vectors @ vectors[31]).astype(np.float32)
        orders, trace = select(similarity, ap, question)
        for arm, scores in (("DP_plain", None), ("DP_ap", ap), ("DP_question", question)):
            with self.subTest(arm=arm):
                np.testing.assert_array_equal(orders[arm], factored_oracle(similarity, scores, BUDGET))
        # Use the ordinary E002 float32 path on a well-conditioned fixture with
        # separated weighted maxima. Cosine diagonal repair changes the plain seed.
        gram = torch.from_numpy(similarity)
        relevance = torch.from_numpy((ap - ap.min()) / np.ptp(ap))
        historical, meta = dpporder(relevance[:, None] * gram * relevance[None, :], BUDGET)
        self.assertEqual(int(meta["degenerate_steps"]), 0)
        np.testing.assert_array_equal(orders["DP_ap"], historical.numpy())
        for arm, order in orders.items():
            self.assertEqual(order.shape, (BUDGET,))
            self.assertEqual(order.dtype, np.dtype("int64"))
            self.assertEqual(len(set(order)), BUDGET)
            self.assertEqual(trace[arm]["fallback_steps"], 0)
        rerun, rerun_trace = select(similarity.copy(), ap.copy(), question.copy())
        for arm in orders:
            np.testing.assert_array_equal(rerun[arm], orders[arm])
        self.assertEqual(trace, rerun_trace)
        self.assertEqual(set(orders), {"DP_plain", "DP_ap", "DP_question"})
        self.assertEqual(orders["DP_plain"][0], 0)
        self.assertEqual(orders["DP_ap"][0], np.argmax(ap))
        self.assertEqual(orders["DP_question"][0], 31)
        self.assertNotEqual(orders["DP_question"].tolist(), orders["DP_ap"].tolist())
        json.dumps(trace, allow_nan=False)

    def test_equal_signal_and_rank_saturation_are_deterministic(self):
        similarity = np.ones((CELLS, CELLS), dtype=np.float32)
        flat = np.zeros(CELLS, dtype=np.float32)
        ap = np.arange(CELLS, dtype=np.float32)
        orders, trace = select(similarity, ap, flat)
        np.testing.assert_array_equal(orders["DP_plain"], np.arange(BUDGET))
        np.testing.assert_array_equal(orders["DP_ap"], np.arange(CELLS - 1, CELLS - 1 - BUDGET, -1))
        np.testing.assert_array_equal(orders["DP_question"], orders["DP_plain"])
        self.assertTrue(trace["DP_question"]["flat_relevance"])
        for info in trace.values():
            self.assertEqual(info["greedy_steps"], 1)
            self.assertEqual(info["fallback_steps"], BUDGET - 1)
            self.assertEqual(info["fallback_reason"], "unresolved_geometry")

    def test_small_positive_relevance_keeps_geometry_and_zero_support_is_reported(self):
        gram = np.eye(CELLS, dtype=np.float32)
        ap = np.linspace(0, 1e-9, CELLS, dtype=np.float32)
        ap[10] = 1
        zero_support = np.zeros(CELLS, dtype=np.float32)
        zero_support[7] = 1
        orders, trace = select(gram, ap, zero_support)
        wanted = np.argsort(-ap, kind="stable")[:BUDGET]
        np.testing.assert_array_equal(orders["DP_ap"], wanted)
        self.assertEqual(trace["DP_ap"]["fallback_steps"], 0)
        self.assertEqual(trace["DP_question"]["fallback_reason"], "zero_relevance")
        np.testing.assert_array_equal(orders["DP_question"],
                                      [7, *(i for i in range(BUDGET) if i != 7)])

    def test_aliased_rows_and_invalid_input(self):
        gram = np.eye(CELLS, dtype=np.float32)
        gram[:3, :3] = 1.0
        # A plausible FP32 roundoff around a perfect duplicate.
        gram[0, 1] = 1 + np.finfo(np.float32).eps
        ap = np.arange(CELLS, dtype=np.float32)
        before = gram.copy()
        orders, trace = select(gram, ap)
        self.assertNotIn(1, orders["DP_plain"])
        self.assertGreater(trace["DP_plain"]["negative_residuals"], 0)
        self.assertLess(trace["DP_plain"]["min_unclipped_residual"], 0)
        np.testing.assert_array_equal(gram, before)
        with self.assertRaisesRegex(ValueError, "float32"):
            select(gram.astype(np.float64), ap)
        with self.assertRaisesRegex(ValueError, "576 finite"):
            select(gram, np.array([np.nan] * CELLS))
        gram[0, 0] = .5
        with self.assertRaisesRegex(ValueError, "unit merger"):
            select(gram, ap)
        indefinite = np.array([[1., .9, .9], [.9, 1., -.9], [.9, -.9, 1.]])
        with self.assertRaisesRegex(ValueError, "negative Cholesky"):
            _greedy(indefinite, np.ones(3), 3)

    def test_question_reads_actual_e002_embedding_method_on_cpu(self):
        import torch
        from shared.engine import Engine

        given = []

        def encode(text, *, add_special_tokens):
            given.append((text, add_special_tokens))
            return [0, 1]

        embedding = torch.nn.Embedding.from_pretrained(torch.tensor(
            [[2., 0.], [0., 1.], [-1., 2.]], dtype=torch.bfloat16,
        ))
        engine = Engine.__new__(Engine)
        engine.tok = SimpleNamespace(encode=encode)
        engine.device = torch.device("cpu")
        engine.model = SimpleNamespace(get_input_embeddings=lambda: embedding)
        per_row = torch.tensor([[2., 1.], [-2., -1.], [1., 0.]], dtype=torch.bfloat16)
        visual = per_row.repeat(CELLS // len(per_row), 1)
        got = question_relevance(engine, visual)
        self.assertEqual(given, [(E006_QUESTION, False)])
        expected = np.tile([1, -1, 2 / np.sqrt(5)], CELLS // len(per_row))
        self.assertEqual(got.dtype, np.dtype("float32"))
        np.testing.assert_allclose(got, expected, atol=1e-7, rtol=0)


if __name__ == "__main__":
    unittest.main()
