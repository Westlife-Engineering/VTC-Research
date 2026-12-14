"""CPU-only selector tests. Run directly, without loading a checkpoint or S²Prune."""

import ast
import math
import unittest
from pathlib import Path

import torch

from selector import select


def previous_divprune(x, k):
    # Isolate the actual E003 function from unrelated package dependencies.
    path = Path(__file__).resolve().parents[2] / "shared" / "routing.py"
    node, = [n for n in ast.parse(path.read_text(encoding="utf-8")).body
             if isinstance(n, ast.FunctionDef) and n.name == "divorder"]
    ns = {"torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)
    v = torch.nn.functional.normalize(x.float(), dim=1, eps=1e-8)
    return ns["divorder"](v @ v.T, k)


def slow(x, k, method, lam, bank):
    # Independently recompute every score from the selected set in double precision.
    v = torch.nn.functional.normalize(x.double(), dim=1)
    gram = (v @ v.T).tolist()
    n = len(v)
    side = math.isqrt(n)
    anomaly = [float(method == "SP")] * n
    if bank is not None:
        m = torch.nn.functional.normalize(bank.double(), dim=1)
        anomaly = [min(1 - float(u @ b) for b in m) for u in v]
    chosen, pivots = [], []
    for _ in range(k):
        score = [-math.inf] * n
        for i in range(n):
            if i in chosen:
                continue
            d = min(1 - gram[i][j] for j in (chosen or range(n)) if i != j)
            coverage = 0.
            if method in ("DY", "SP"):
                for j in chosen:
                    if abs(i // side - j // side) <= 1 and abs(i % side - j % side) <= 1:
                        coverage = max(coverage, anomaly[j] * gram[i][j])
            score[i] = anomaly[i] if method == "AN" else d + lam * max(0., anomaly[i] - coverage)
        chosen.append(score.index(max(score)))
        pivots.append(max(score))
    return chosen, torch.tensor(pivots)


class TestSelector(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(42)
        self.x = torch.randn(16, 11, generator=g)
        self.bank = torch.randn(13, 11, generator=g)

    def test_slow_oracle(self):
        for method in ("V", "AN", "ST", "DY", "SP"):
            with self.subTest(method=method):
                bank = None if method in ("V", "SP") else self.bank
                lam = 0. if method in ("V", "AN") else 0.5
                order, trace = select(self.x, 16, method, lam, bank)
                ids, scores = slow(self.x, 16, method, lam, bank)
                self.assertEqual(order.tolist(), ids)
                self.assertEqual(order.unique().numel(), 16)
                torch.testing.assert_close(trace["pivots"], scores)

    def test_zero_lambda_matches_original_order_and_scores(self):
        x = torch.randn(576, 27, generator=torch.Generator().manual_seed(8)).bfloat16()
        bank = x[:17]
        ids, previous = previous_divprune(x, 192)
        for method in ("V", "ST", "DY", "SP"):
            order, trace = select(x, 192, method, bank=bank if method in ("ST", "DY") else None)
            self.assertTrue(torch.equal(order, ids))
            self.assertTrue(torch.equal(trace["pivots"], previous["pivots"]))

    def test_ties_zero_and_duplicate_features(self):
        for value in (0., 1.):
            x = torch.full((9, 4), value)
            for method in ("V", "AN", "ST", "DY", "SP"):
                order, trace = select(x, 9, method, bank=x if method in ("AN", "ST", "DY") else None)
                self.assertEqual(order.tolist(), list(range(9)))
                self.assertTrue(torch.isfinite(trace["pivots"]).all())

    def test_diagnostic_snapshots_do_not_change_routing(self):
        from evaluate import scale_diagnostics, summarize_scales
        x = torch.eye(576)
        bank = x[:1]
        plain, _ = select(x, 192, "DY", 1., bank)
        ids, trace = select(x, 192, "DY", 1., bank, trace_scale=True)
        self.assertTrue(torch.equal(plain, ids))
        row = dict(anomaly=trace["anomaly"].tolist(), selection_order=ids.tolist(),
                   diversity_before_pick={k: v.tolist() for k, v in trace["diversity_before_pick"].items()})
        self.assertEqual(scale_diagnostics(row)["after_191_q50"], (1., 1., 1.))
        row["diversity_before_pick"]["191"] = [0.] * 576
        entry = scale_diagnostics(row)["after_191_q50"]
        self.assertIsNone(entry[2])
        self.assertEqual(summarize_scales({("a", "x"): [entry]})["a"]["x"]["valid"], 0)

    def test_no_wrap_and_diagonal_included(self):
        # Once 0 is selected, 1, 3 and 4 are covered. Position 2 remains eligible.
        x = torch.ones(9, 4)
        for method, bank in (("DY", -x), ("SP", None)):
            order, trace = select(x, 9, method, 1., bank)
            self.assertEqual(order[:4].tolist(), [0, 2, 6, 8])
            self.assertEqual(trace["covered_at_pick"][:4].tolist(), [0.] * 4)
            self.assertTrue((trace["covered_at_pick"][4:] > 0).all())
        # A row boundary separates 2 and 3, despite contiguous flat indices.
        x[2] = -1
        x[3] = -1
        self.assertEqual(select(x, 2, "DY", 4., torch.ones(1, 4))[0].tolist(), [2, 3])

    def test_exact_bank_search_last_chunk_and_unscaled_distance(self):
        x = torch.eye(4)
        bank = torch.cat([x[:1].expand(2048, -1), x[2:3]])
        order, trace = select(x, 3, "AN", bank=bank)
        self.assertEqual(order.tolist(), [1, 3, 0])
        self.assertEqual(trace["anomaly"].tolist(), [0., 1., 0., 1.])
        self.assertEqual(select(x, 1, "AN", bank=-x[:1])[1]["pivots"].item(), 2.)

    def test_reject_invalid_inputs(self):
        x = self.x
        for method in ("AN", "ST", "DY"):
            for bank in (None, x[:0], x[:, :2], x * torch.nan):
                with self.assertRaises(ValueError):
                    select(x, 3, method, bank=bank)
        for args in ((x * torch.inf, 2, "V"), (x[:-1], 2, "SP"), (x, 17, "V"),
                     (x, 0, "V"), (x, 1, "other"), (x, 1, "V", 1.), (x, 2, "SP", -1.),
                     (x, 3, "DY", float("nan"), self.bank), (x, 3, "SP", 1., self.bank)):
            with self.assertRaises(ValueError):
                select(*args)


if __name__ == "__main__":
    unittest.main()
