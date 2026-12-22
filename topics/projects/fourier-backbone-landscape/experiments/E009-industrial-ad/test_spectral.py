"""CPU checks for the Fourier tracing and orthonormal DCT diagnostics."""

import os
import unittest

import torch

from spectral import NORM, expected_positions, frequency_diagnostics, load_upstream, observe_dct


class SpectralTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, cls.operator, cls.commit = load_upstream(os.environ["E009_FOURIER_SOURCE"])

    def test_real_operator_is_unchanged_by_the_tap(self):
        generator = torch.Generator().manual_seed(42)
        values = torch.randn(1, 576, 3, generator=generator).bfloat16()
        operator = self.operator
        baseline = operator.compress(values, 24, 24, 16, 16, norm=NORM)
        original_dct = operator.dct2
        with observe_dct(operator) as captures:
            observed = operator.compress(values, 24, 24, 16, 16, norm=NORM)
        self.assertIs(operator.dct2, original_dct)
        self.assertTrue(torch.equal(observed, baseline))
        self.assertEqual(len(captures), 1)
        x, coefficients, norm = captures[0]
        self.assertEqual(x.shape, (1, 3, 24, 24))
        self.assertTrue(torch.equal(x.flatten(-2).transpose(-1, -2), values.float()))
        self.assertEqual(norm, NORM)
        self.assertAlmostEqual(float(coefficients.square().sum() / x.square().sum()), 1, places=5)
        self.assertEqual(len(frequency_diagnostics(captures[0], operator.idct2)["residual"]), 576)

    def test_frequency_energy_and_reconstruction(self):
        coefficients = torch.zeros(1, 2, 24, 24)
        coefficients[0, 0, 0, 0] = 6
        coefficients[0, 1, 0, 0] = 8
        coefficients[0, 0, 2, 1] = 3
        coefficients[0, 1, 0, 16] = 4
        coefficients[0, 1, 16, 0] = 4
        x = self.operator.idct2(coefficients, norm=NORM)
        record = frequency_diagnostics((x, coefficients, NORM), self.operator.idct2)
        self.assertEqual(record["dct_grid"], [24, 24])
        self.assertEqual(record["dct_crop"], [[0, 16], [0, 16]])
        self.assertAlmostEqual(record["energy"], 109 / 141)
        self.assertAlmostEqual(record["energy_ac"], 9 / 41)
        self.assertAlmostEqual(record["rms"], (32 / (2 * 24 * 24))**0.5, places=6)
        spatial = torch.tensor(record["residual"]).view(24, 24)
        self.assertAlmostEqual(float(spatial.square().mean().sqrt()), record["rms"], places=6)

    def test_zero_denominators(self):
        coefficients = torch.zeros(1, 1, 24, 24)
        zero = frequency_diagnostics((coefficients, coefficients, NORM), self.operator.idct2)
        self.assertIsNone(zero["energy"])
        self.assertIsNone(zero["energy_ac"])
        self.assertEqual(zero["rms"], 0)

        coefficients[..., 0, 0] = 8
        x = self.operator.idct2(coefficients, norm=NORM)
        dc = frequency_diagnostics((x, coefficients, NORM), self.operator.idct2)
        self.assertEqual(dc["energy"], 1)
        self.assertIsNone(dc["energy_ac"])
        self.assertEqual(dc["rms"], 0)

    def test_observer_restores_operator_when_forward_raises(self):
        original_dct = self.operator.dct2
        with self.assertRaisesRegex(RuntimeError, "failed"):
            with observe_dct(self.operator):
                raise RuntimeError("failed")
        self.assertIs(self.operator.dct2, original_dct)

    def test_mrope_for_raster_grid(self):
        positions = expected_positions(begin=2, length=8, side=2)
        expected = torch.tensor([[[0, 1, 2, 2, 2, 2, 4, 5]],
                                 [[0, 1, 2, 2, 3, 3, 4, 5]],
                                 [[0, 1, 2, 3, 2, 3, 4, 5]]])
        self.assertTrue(torch.equal(positions, expected))


if __name__ == "__main__":
    unittest.main()
