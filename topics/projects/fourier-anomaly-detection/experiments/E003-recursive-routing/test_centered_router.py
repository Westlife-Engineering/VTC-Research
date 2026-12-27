"""R36 synthetic CPU controls. No registered support or prediction data."""
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

import centered_router as cr
from frontend import Fields, FULL_GRID, P61, fit, native, normalize, unit_rows
from route_arms import row_signature
from runio import sha_tensor


def fixture(high=False):
    rng = torch.Generator().manual_seed(83)
    normal = np.random.default_rng(68).random((12, 4, 576), dtype=np.float32)
    raw = torch.randn(12 * 576, 16, generator=rng).bfloat16()
    raw[:, 0] += 2
    bank = NS(n=12, normal=normal, stats={P61: fit(normal)}, raw={"merger": raw})
    f = Fields(NS(query=torch.randn(576, 16, generator=rng).bfloat16()), bank)
    for layer in (8, 16, 24):
        f.saved[f"layer{layer}"] = torch.full((576,), 2. if high else 0., dtype=torch.float32)
    return f


class CenteredTest(unittest.TestCase):
    def test_double_centered_gram(self):
        q = normalize(torch.randn(37, 16, generator=torch.Generator().manual_seed(7)))
        g = q.double().numpy() @ q.double().numpy().T
        h = np.eye(len(q)) - 1 / len(q)
        c = h @ g @ h
        length = np.sqrt(np.diag(c))
        expected = c / np.outer(length, length)
        center = cr._mean(q)
        actual, count = cr.direction(q, center)
        self.assertEqual(count, 0)
        np.testing.assert_allclose(actual, expected, atol=2.e-5, rtol=0.)
        self.assertTrue(cr.verify(q, center, actual, count))
        actual[1, 3] += .1
        with self.assertRaises(AssertionError):
            cr.verify(q, center, actual, count)

    def test_zero_and_eps(self):
        center = torch.tensor([1., 0.])
        q = torch.tensor([[1., 0.], [1., cr.EPS / 2], [1., cr.EPS], [1., cr.EPS * 2]])
        matrix, count = cr.direction(q, center)
        self.assertEqual(count, 2)
        self.assertEqual((matrix[0, 1], matrix[0, 2], matrix[2, 3]), (1., 0., 1.))
        self.assertTrue(cr.verify(q, center, matrix, count))
        with self.assertRaises(AssertionError):
            cr.verify(q, center, matrix, 3)
        q = center.expand(576, -1)
        matrix, count = cr.direction(q, cr._mean(q))
        self.assertEqual(count, 576)
        np.testing.assert_array_equal(matrix, np.ones((576, 576), np.float32))

    def test_unnormalized_product_and_permutation(self):
        raw = torch.tensor([[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 0, 0], [-1, 0, 0, 0]],
                           dtype=torch.bfloat16)
        center, shifted = cr.support_centers(raw)
        self.assertEqual(center.tolist(), [0., .25, 0., 0.])
        self.assertEqual(shifted.tolist(), [0., 0., 0., .25])
        cr.verify_support(raw, (center, shifted), unit_rows(raw))
        with self.assertRaises(AssertionError):
            cr.verify_support(raw, (center, center), unit_rows(raw))
        with self.assertRaises(AssertionError):
            cr.support_centers(raw.float())
        with self.assertRaises(AssertionError):
            cr.support_centers(raw[:, :3])
        with self.assertRaises(AssertionError):
            cr.direction(torch.eye(3), center)

    def test_high_skips_every_center(self):
        f = fixture(high=True)
        maps, gram = f.maps, f.gram
        # An already formed gate and Gram suffice. No support tensor or residual.
        field = NS(bank=NS(normal=f.bank.normal, stats=f.bank.stats), maps=maps, gram=gram)
        expected = cr.joint.select(maps[0], gram, 192, "joint")[0]
        for arm in [cr.CHECK, *cr.ARMS]:
            order, info = cr.pick(field, arm)
            np.testing.assert_array_equal(order, expected)
            self.assertEqual((info["branch"], info["action"]), ("H", cr.lc.JOINT))
            self.assertFalse({"center_sha", "residual_sha", "fallback", "source"} & info.keys())

    def test_low_original_centered_and_replay(self):
        f = fixture()
        order, identity = cr.pick(f, cr.CHECK)
        self.assertEqual((identity["branch"], identity["action"]), ("L", cr.LOW))
        self.assertEqual(identity["residual_sha"], row_signature(f.residual))
        expected = native.select(cr.LOW, FULL_GRID, 192, f.gram, f.maps[0], f.residual)[0]
        np.testing.assert_array_equal(order, expected)
        p, shifted = cr.support_centers(f.bank.raw["merger"])
        centers = [f.query.double().mean(0).float(), p, shifted]
        results = {}
        for arm, center in zip(cr.ARMS, centers, strict=True):
            order, row = cr.pick(f, arm)
            results[arm] = (order, row)
            json.dumps(row, allow_nan=False)
            self.assertEqual(row["center_rows"], 576 if arm == "r36_image" else 12*576)
            self.assertEqual(row["center_sha"], sha_tensor(center))
            self.assertEqual(row["source"], arm)
            self.assertTrue(all(row[k] == v for k, v in identity.items() if k != "residual_sha"))
            delta = f.query - center
            norm = torch.linalg.vector_norm(delta, dim=1)
            direction = delta / norm.clamp_min(cr.EPS)[:, None]
            direction[norm < cr.EPS] = f.query[norm < cr.EPS]
            gram = (direction @ direction.T).numpy()
            self.assertEqual(row["residual_sha"], row_signature(gram))
            expected = native.select(cr.LOW, FULL_GRID, 192, f.gram, f.maps[0], gram)[0]
            np.testing.assert_array_equal(order, expected)
        self.assertEqual(results["r36_product"][1]["center_norm"], results["r36_offset"][1]["center_norm"])

        # No CHECK or nearest-neighbor objects exist on this replay path.
        bank = NS(n=12, normal=f.bank.normal, stats=f.bank.stats, raw=f.bank.raw)
        replay = NS(bank=bank, query=f.query, maps=f.maps, gram=f.gram)
        with patch.object(cr, "support_centers", wraps=cr.support_centers) as build:
            for arm in reversed(cr.ARMS):
                order, row = cr.pick(replay, arm)
                np.testing.assert_array_equal(order, results[arm][0])
                self.assertEqual(row, results[arm][1])
            self.assertEqual(build.call_count, 1)
        with self.assertRaises(AssertionError):
            cr.pick(replay, cr.CHECK)

    def test_input_contract(self):
        for arm in [cr.CHECK, *cr.ARMS]:
            self.assertEqual(cr.needs(arm), ((8, 16, 24), ("merger", "layer8", "layer16", "layer24")))
        with self.assertRaises(KeyError):
            cr.needs("r36_other")
        with self.assertRaises(AssertionError):
            cr.pick(None, "r36_product", 0)
        with self.assertRaises(TypeError):
            cr.pick(None, "r36_product", label=0)


if __name__ == "__main__":
    unittest.main()
