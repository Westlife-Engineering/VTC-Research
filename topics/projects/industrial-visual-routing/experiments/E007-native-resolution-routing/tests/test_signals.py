"""Image-level signals: standardisation by the product's own normal references, the E006
formulas behind PKB0131, TM0190, MS0297 and CP31, and the ways the 576-cell quantities
are carried to another grid."""
from __future__ import annotations

import unittest

import numpy as np

from e007 import signals


def maps(rng, images, cells):
    return rng.gamma(2.0, 0.05, size=(images, 4, cells)).astype(np.float32)


def independent(m, loc, disp, top_cells, cp_pair):
    """The formulas as E006 states them: Z over four layers, top-k means, positive mass."""
    z = (np.asarray(m, dtype=np.float64) - loc[:, None]) / disp[:, None]
    four, three = z.mean(axis=0), z[1:].mean(axis=0)
    top = np.sort(four)[::-1]
    v = {k: top[:cells].mean() for k, cells in zip((1, 2, 3), top_cells)}  # mean of the k largest cells
    background = four.mean()
    mass = np.cumsum(np.sort(np.maximum(three, 0.0))[::-1])
    return dict(
        pkb=v[2] + 0.375 * (v[2] - v[1]) + 0.0625 * background,  # top-2 mean pushed away from the lone top cell
        tm=(8 * v[2] + 12 * v[3]) / 20 + 0.125 * background,
        ms=v[2] + 0.5 * background,
        cp31=mass[cp_pair[0] - 1] / mass[cp_pair[1] - 1],
    )


class Signals(unittest.TestCase):
    def test_layer_constants_are_medians_over_references_and_cells(self):
        rng = np.random.default_rng(0)
        normal = maps(rng, 9, 200)
        loc, disp = signals.layer_constants(normal)
        for layer in range(4):
            values = normal[:, layer, :].astype(np.float64).ravel()
            self.assertAlmostEqual(loc[layer], np.median(values), places=15)
            self.assertAlmostEqual(disp[layer], max(np.median(np.abs(values - np.median(values))), 1e-8), places=15)
        flat = np.ones((3, 4, 200), dtype=np.float32)
        self.assertEqual(signals.layer_constants(flat)[1].tolist(), [1e-8] * 4)

    def test_raw_signals_are_the_e006_formulas(self):
        rng = np.random.default_rng(1)
        for cells in (576, 1872, 1344):
            normal = maps(rng, 6, cells)
            loc, disp = signals.layer_constants(normal)
            m = maps(rng, 1, cells)[0]
            got = signals.raw_signals(m, loc, disp, cells)
            wide = tuple(signals.round_ratio(k, 576, cells) for k in (1, 2, 3))
            pair = ((cells + 6) // 12, (cells + 1) // 3)
            self.assertEqual(signals.concentration_pair(cells, False), pair)
            self.assertEqual(signals.peak_scales(cells, True), wide)
            default, wider = independent(m, loc, disp, (1, 2, 3), pair), independent(m, loc, disp, wide, pair)
            for key in ("pkb", "tm", "ms"):
                self.assertAlmostEqual(got[key], default[key], places=12, msg=key)
                self.assertAlmostEqual(got[key + "_w"], wider[key], places=12, msg=key)
            self.assertAlmostEqual(got["cp31"], default["cp31"], places=12)
            self.assertAlmostEqual(got["cp31_plain"], independent(m, loc, disp, (1, 2, 3), (48, 192))["cp31"], places=12)

    def test_at_576_cells_every_mapping_is_the_e006_quantity(self):
        rng = np.random.default_rng(2)
        model = signals.SignalModel(maps(rng, 6, 576), 576)
        got = model(maps(rng, 1, 576)[0])
        for key in ("pkb", "tm", "ms"):
            self.assertEqual(got[key], got[key + "_w"])
        self.assertEqual(got["cp31"], got["cp31_plain"])

    def test_standardisation_uses_the_reference_median_and_mad(self):
        rng = np.random.default_rng(3)
        normal = maps(rng, 8, 640)
        model = signals.SignalModel(normal, 640)
        raw = [signals.raw_signals(normal[i], model.loc, model.disp, 640) for i in range(8)]
        probe = maps(rng, 1, 640)[0]
        got = model(probe)
        for key in signals.STANDARDISED:
            values = np.array([r[key] for r in raw])
            center = np.median(values)
            spread = max(np.median(np.abs(values - center)), 1e-8)
            self.assertAlmostEqual(model.center[key], center, places=15)
            self.assertAlmostEqual(model.spread[key], spread, places=15)
            value = signals.raw_signals(probe, model.loc, model.disp, 640)[key]
            self.assertAlmostEqual(got[key], (value - center) / spread / 1.4826, places=12, msg=key)
        zero = model(np.zeros((4, 640), np.float32))
        self.assertTrue(all(np.isfinite(zero[k]) for k in signals.STANDARDISED))
        plain = signals.raw_signals(np.zeros((4, 640), np.float32), model.loc, model.disp, 640)
        self.assertEqual((zero["cp31"], zero["cp31_plain"]), (plain["cp31"], plain["cp31_plain"]))  # ratios, never standardised

    def test_concentration_needs_an_ordered_pair_and_handles_no_positive_mass(self):
        three = np.array([-1.0, 0.5, 2.0, 1.5, 0.0])
        self.assertAlmostEqual(signals.concentration(three, (2, 3)), 3.5 / 4.0)
        self.assertEqual(signals.concentration(np.full(5, -1.0), (1, 3)), 0.0)
        with self.assertRaises(AssertionError):
            signals.concentration(three, (3, 3))

    def test_state_records_the_grid_and_the_carried_pairs(self):
        model = signals.SignalModel(maps(np.random.default_rng(4), 4, 625), 625)
        state = model.state()
        self.assertEqual((state["cells"], state["concentration_pair"], state["wide_peaks"]), (625, [52, 208], [1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
