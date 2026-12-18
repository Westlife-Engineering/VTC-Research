"""Synthetic CPU regressions for the locked block-16 search and routing maps."""

import json
import unittest

import numpy as np
import torch
from torch.nn import functional as F

import features6
import patch_routes as patch
import routes


def _fixture():
    generator = torch.Generator().manual_seed(971)
    n, d = patch.PATCH_ROWS, patch.FEATURE_WIDTH
    q = torch.randn(n, d, generator=generator)
    q[:, 0] += 7
    vectors = torch.randn(3, n, d, generator=generator)
    vectors[0, :, 0] -= 6
    vectors[1, :, 0] += 7
    vectors[2, :, 0] -= 2
    bank = F.normalize(vectors.flatten(0, 1), dim=1)
    return q.bfloat16(), bank


class PatchRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.q, cls.bank = _fixture()
        cls.orders, cls.maps, cls.trace = patch.select(cls.q, cls.bank)

    def test_original_an16_and_ap192_exact(self):
        a16, ref16 = features6.patch_scores(self.q, self.bank, need_template=True)
        old = routes.select_routes(
            sim=torch.eye(576), a0=torch.zeros(576), layer_anomaly={16: a16}, reference16=ref16,
            config_ids=("AN16", "AP192"),
        )
        for arm in ("AN16", "AP192"):
            with self.subTest(arm=arm):
                np.testing.assert_array_equal(self.maps[arm], old.anomalies[old.anomaly_keys[arm]])
                np.testing.assert_array_equal(self.orders[arm], old.orders[arm])

    def test_new_maps_match_independent_full_matrix_reference(self):
        q, bank = self.q, self.bank
        unit = features6.normalize(q)
        chunks = [unit @ block.T for block in bank.split(4608)]
        scores = torch.cat(chunks, dim=1)
        d = 1.0 - scores.clamp(-1, 1)
        nearest_ids = d.argsort(dim=1, stable=True)[:, :5]
        n = patch.PATCH_ROWS
        self.assertEqual(self.trace["nearest_image_index"], 1)
        first_r = scores[:, :n].max(dim=1).values.clamp(-1, 1)
        image_r = scores[:, n:2 * n].max(dim=1).values.clamp(-1, 1)
        a = d.min(dim=1).values
        hits = bank[nearest_ids]
        l2 = ((unit[:, None] - hits) ** 2).sum(dim=2)
        generator = torch.Generator().manual_seed(42)
        sample = torch.randperm(n, generator=generator)[:512]
        tau = l2[sample].median().clamp_min(1e-8)
        self.assertEqual(self.trace["soft_tau_squared_l2"], tau.item())
        mean = (unit - hits.mean(dim=1)).norm(dim=1)
        soft = (unit - (hits * torch.softmax(-l2 / tau, dim=1)[:, :, None]).sum(dim=1)).norm(dim=1)

        def cell_max(value):
            return value.reshape(-1, 4).max(dim=1).values

        first = 0.5 + 0.5 * cell_max(first_r)
        expected = {
            "PA_mean5": cell_max(mean) * first,
            "PA_soft5": cell_max(soft) * first,
            "PA_image": cell_max(a) * (0.5 + 0.5 * cell_max(image_r)),
            "PA_patch": cell_max(a * (0.5 + 0.5 * first_r)),
            "PA_local": cell_max(a * (0.5 + 0.5 * image_r)),
        }
        for arm, want in expected.items():
            with self.subTest(arm=arm):
                np.testing.assert_array_equal(self.maps[arm], want.numpy())
                np.testing.assert_array_equal(self.orders[arm], want.argsort(descending=True, stable=True)[:192].numpy())
        self.assertFalse(np.array_equal(self.maps["AP192"], self.maps["PA_patch"]))
        self.assertFalse(np.array_equal(self.maps["PA_image"], self.maps["PA_local"]))

    def test_top5_boundary_ties_and_global_reference_order(self):
        distances = torch.tensor([
            [1, 2, 1, 1, 0, 1, 1, 2, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 2, 3, 4, 0, 2, 3, 0, 0, 0],
        ], dtype=torch.float32)
        values, indices, repaired = patch._top_nearest_block(distances, 5)
        expected = distances.argsort(dim=1, stable=True)[:, :5]
        torch.testing.assert_close(indices, expected, atol=0, rtol=0)
        torch.testing.assert_close(values, distances.gather(1, expected), atol=0, rtol=0)
        self.assertEqual(repaired, 2)

        n = patch.PATCH_ROWS
        bank = torch.tensor([0.0, 1.0, 0.0]).repeat(3 * n, 1)
        matching = torch.tensor([0, 32, 4590, 4608, 4610, 4611, 4630])
        bank[matching] = torch.tensor([1.0, 0.0, 0.0])
        unit = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        result = patch._search(unit, bank, nearest_image=2)
        torch.testing.assert_close(result.ids[0], matching[:5], atol=0, rtol=0)
        torch.testing.assert_close(result.ids[1], torch.arange(5), atol=0, rtol=0)
        torch.testing.assert_close(result.anomaly, torch.tensor([0.0, 1.0]), atol=0, rtol=0)
        torch.testing.assert_close(result.nearest_ref_similarity, torch.tensor([1.0, 0.0]), atol=0, rtol=0)

    def test_single_reference_makes_image_refactors_identical(self):
        orders, maps, trace = patch.select(self.q, self.bank[:patch.PATCH_ROWS])
        self.assertEqual(trace["nearest_image_index"], 0)
        for a, b in (("AP192", "PA_image"), ("PA_patch", "PA_local")):
            np.testing.assert_array_equal(maps[a], maps[b])
            np.testing.assert_array_equal(orders[a], orders[b])

    def test_fallbacks_and_outputs(self):
        self.assertEqual(list(self.maps), list(patch.ARMS))
        self.assertEqual(list(self.orders), list(patch.ARMS))
        json.dumps(self.trace, allow_nan=False)
        for arm in patch.ARMS:
            self.assertEqual(self.maps[arm].shape, (576,))
            self.assertEqual(self.maps[arm].dtype, np.float32)
            self.assertEqual(self.orders[arm].shape, (192,))
            self.assertEqual(self.orders[arm].dtype, np.int64)
            self.assertEqual(np.unique(self.orders[arm]).size, 192)
        closest, similarity = patch._nearest_reference(torch.zeros(3, 1), torch.ones(2 * patch.PATCH_ROWS, 1))
        self.assertEqual(closest, 0)
        self.assertEqual(similarity.item(), 0)
        state = torch.random.get_rng_state().clone()
        tau, floored = patch._temperature(torch.zeros(6, 5))
        torch.testing.assert_close(state, torch.random.get_rng_state(), atol=0, rtol=0)
        self.assertEqual(tau.item(), torch.tensor(1e-8).item())
        self.assertTrue(floored.item())
        with self.assertRaisesRegex(ValueError, "complete unit FP32"):
            patch.select(self.q, self.bank[:-1])
        with self.assertRaisesRegex(ValueError, "BF16"):
            patch.select(self.q.float(), self.bank)


if __name__ == "__main__":
    unittest.main()
