from itertools import product
import unittest

import torch

import envelope
import routing


class EnvelopeTests(unittest.TestCase):
    def test_original_raster_tie_order_applies_to_oracle(self):
        distances = torch.tensor([[1., 0., 0., 0.], [1., 1., 1., 0.]])
        mask = torch.tensor([False, True, True, False])
        result = envelope.selections(distances, distances.mean(0), mask, 2)
        self.assertEqual(result["idx"]["convex_oracle"], [0, 1])
        self.assertEqual(result["positive"]["convex_oracle"], 1)
        self.assertEqual(result["idx"]["free_oracle"], [1, 2])
        self.assertEqual(result["positive"]["free_oracle"], 2)
        self.assertEqual(result["image_best_rule"], "min")
        self.assertEqual(result["idx"]["image_best"], result["idx"]["min"])

    def test_per_image_tie_chooses_min_even_when_indices_differ(self):
        distances = torch.tensor([[4., 2., 3.], [4., 8., 3.]])
        mask = torch.tensor([True, True, False])
        result = envelope.selections(distances, distances.mean(0), mask, 1)
        self.assertEqual(result["idx"]["min"], [0])
        self.assertEqual(result["idx"]["equal"], [1])
        self.assertEqual(result["image_best_rule"], "min")
        self.assertEqual(result["idx"]["image_best"], [0])
        mask[0] = False
        result = envelope.selections(distances, distances.mean(0), mask, 1)
        self.assertEqual(result["image_best_rule"], "equal")
        self.assertEqual(result["idx"]["image_best"], [1])

    def test_interval_oracle_matches_exhaustive_mixtures(self):
        fixtures = (
            torch.tensor([[1., 0., 2., 3.], [1., 1., 0., 4.]]),
            torch.tensor([[0., 2., 1., 0.], [2., 1., 1., 2.]]),
        )
        for distances in fixtures:
            mixtures = [
                distances[0] * weight + distances[1] * (1 - weight)
                for values in product((0., .5, 1.), repeat=distances.shape[1])
                for weight in [torch.tensor(values)]
            ]
            for k in range(1, distances.shape[1] + 1):
                indices = torch.stack([routing.select(score, k) for score in mixtures])
                for values in product((False, True), repeat=distances.shape[1]):
                    mask = torch.tensor(values)
                    result = envelope.selections(distances, mixtures[17], mask, k)
                    self.assertEqual(result["positive"]["convex_oracle"],
                                     int(mask[indices].sum(dim=1).max()))
                    self.assertEqual(result["positive"]["free_oracle"], min(k, sum(values)))

    def test_paired_accounting_distinguishes_new_coverage_and_depth(self):
        def record(positive_cells, min_hits, r3_hits, upper_hits):
            counts = dict(min=min_hits, equal=min_hits, r3=r3_hits, image_best=min_hits,
                          convex_oracle=upper_hits, free_oracle=positive_cells)
            return dict(
                positive_cells=positive_cells,
                modes={mode: {str(k): {"positive": counts} for k in envelope.BUDGETS}
                       for mode in envelope.MODES},
            )

        records = [record(3, 0, 2, 2), record(5, 1, 0, 4), record(6, 2, 1, 5)]
        summary, comparisons = envelope.aggregate("dev1", records)
        row = next(r for r in summary if r["method"] == "convex_oracle")
        self.assertEqual((row["hit_workpieces"], row["positive_hits"]), (3, 11))
        self.assertAlmostEqual(row["positive_recall"], 11 / 14)
        change = next(r for r in comparisons if r["method"] == "convex_oracle" and r["baseline"] == "min")
        self.assertEqual((change["new_workpieces"], change["lost_workpieces"]), (1, 0))
        self.assertEqual(change["positive_hits_in_new_workpieces"], 2)
        self.assertEqual(change["additional_hits_in_already_covered_workpieces"], 6)
        self.assertEqual(change["net_positive_hits"], 8)
        change = next(r for r in comparisons if r["method"] == "r3" and r["baseline"] == "min")
        self.assertEqual((change["new_workpieces"], change["lost_workpieces"]), (1, 1))
        self.assertEqual(change["fewer_hits_in_still_covered_workpieces"], 1)
        self.assertEqual(change["net_positive_hits"], 0)
