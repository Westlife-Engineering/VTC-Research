"""Cross-check the E001 stateful trajectory against the E007 endpoint kernel."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .assets import AP192, MERGER, P61, historical_cutoff
from .native import RUN_ROOT, select
from .policy import LOW_FIXED, LOW_LINEAR, SIDE, UP_BASE, UP_RANK, carried, fit, policy
from .router import required_taps
from e007 import select as reference


class BankTest(unittest.TestCase):
    def test_taps_and_legacy_threshold_budgets(self):
        self.assertEqual(required_taps(AP192), (16,))
        self.assertEqual(required_taps(P61), (8, 16, 24))
        self.assertEqual(required_taps(MERGER), ())
        self.assertEqual(carried(178, 192), 178)
        self.assertEqual(carried(178, 72), 67)
        self.assertEqual(carried(4, 72), 2)
        self.assertEqual(carried(48, 72), 18)
        self.assertIsNone(historical_cutoff(P61, "VisA", "candle", 72))
        self.assertIsNone(historical_cutoff(MERGER, "KSDD2", "surface", 192))

    def test_merger_only_normal_scaling(self):
        rng = np.random.default_rng(42)
        normal = rng.normal(size=(12, 1, 576)).astype(np.float32)
        fitted = fit(normal)
        field = normal.mean(0)
        branch, action, values = policy(field, fitted, 192)
        self.assertEqual(branch, "L")
        self.assertEqual(action, LOW_LINEAR)
        self.assertLess(values["PKB0131"], 1.255)
        levels = np.zeros((1, 576), dtype=np.float32)
        levels[:, :4] = 42.0
        branch, action, values = policy(levels, fitted, 72)
        self.assertEqual((branch, action), ("U", None))
        self.assertGreaterEqual(values["CP31"], 0.435696935861624)

    def test_full_and_partial_trajectories(self):
        rng = np.random.default_rng(21)
        RUN_ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=RUN_ROOT) as temp, patch.object(reference, "R", Path(temp)):
            try:
                for shape, k in (((24, 24), 192), ((10, 13), 72)):
                    n = shape[0] * shape[1]
                    x = rng.normal(size=(n, 32)).astype(np.float32)
                    y = rng.normal(size=(n, 32)).astype(np.float32)
                    x /= np.linalg.norm(x, axis=1, keepdims=True)
                    y /= np.linalg.norm(y, axis=1, keepdims=True)
                    gram, residual = x @ x.T, y @ y.T
                    anomaly = rng.uniform(0.1, 1.0, size=n).astype(np.float32)
                    distance = np.float32(1) - gram
                    residue_distance = np.float32(1) - residual
                    fixed = np.full(k, 0.1, dtype=np.float32)
                    scenarios = {
                        LOW_FIXED: dict(lam=2.0, beta=fixed, residual_distance=residue_distance),
                        LOW_LINEAR: dict(lam=2.0, beta=reference.linear_beta(k),
                                         residual_distance=residue_distance, coverage=reference.RANK,
                                         residual_sim=residual),
                        UP_RANK: dict(lam=8.0, beta=fixed, coverage=reference.RANK, residual_sim=residual),
                        UP_BASE: dict(lam=8.0, beta=fixed),
                        SIDE: dict(lam=4.0),
                    }
                    expected = {}
                    for action, kwargs in scenarios.items():
                        target, _ = reference.trajectory(*shape, distance, gram, anomaly, k=k, **kwargs)
                        expected[action] = target
                        actual, details = select(action, shape, k, gram, anomaly, residual)
                        np.testing.assert_array_equal(actual, target)
                        self.assertEqual(details["steps"], k)
                    actual, details = select(None, shape, k, gram, anomaly, residual, trace=True)
                    width = carried(178, k)
                    x = len(set(expected[UP_RANK][:width]) - set(expected[UP_BASE][:width]))
                    winner = UP_BASE if x >= carried(4, k) else UP_RANK
                    np.testing.assert_array_equal(actual, expected[winner])
                    self.assertEqual(details["x"], x)
                    self.assertEqual(details["steps"], k + width)
                    for action in (UP_RANK, UP_BASE):
                        self.assertEqual(details["prefixes"][action], expected[action][:width].tolist())
            finally:
                reference._kernel.cache_clear()


if __name__ == "__main__":
    unittest.main()
