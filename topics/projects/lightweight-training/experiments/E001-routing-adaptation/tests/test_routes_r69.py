"""Synthetic parity for small-support LF, UB and R69. No historical banks or fits."""
import ast
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from lt.routes import Routes, route
from lt.routes_r69 import E003, TAPS, _fields, fit_gate, gate_score


def features(edge=16, *, taps=TAPS, width=3584, dim=1280):
    n = edge**2
    return {"z": torch.randn(n, width).bfloat16(), "hw": (edge, edge),
            **{f"h{t}": torch.randn(n, 4, dim).bfloat16() for t in taps}}


def legacy_classifier():
    # Only lift the stateless decision. Its original product-specific cutoffs
    # and all bank accessors are intentionally excluded.
    path = E003 / "simple_medoid.py"
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)
                and n.name == "classify")
    actions = SimpleNamespace(UP_BASE="ub", LOW_FIXED="lf")
    env = dict(np=np, math=math, base=SimpleNamespace(bg=SimpleNamespace(old=actions)))
    exec(compile(ast.Module([node], []), str(path), "exec"), env)
    return env["classify"]


class TestR69(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261228)

    def test_balanced(self):
        # Equal product weights assign three replicas to product a's sole value.
        sample = {"a": [2], "b": [1, 6, 8], "c": [5, 6, 9]}
        fit = fit_gate(sample, 1, (16, 16))
        weighted = np.array([2, 2, 2, 1, 6, 8, 5, 6, 9])
        self.assertEqual(fit["median"], np.median(weighted))
        self.assertEqual(fit["mad"], np.median(abs(weighted - np.median(weighted))))
        self.assertEqual(fit["cut"], 5. + 1.255*1.4826*3.)
        self.assertEqual(fit, fit_gate({p: values[::-1] for p, values in sample.items()}, 1, (16, 16)))
        even = fit_gate({"a": [0, 1, 2], "b": [4]}, 2, (16, 16))
        self.assertEqual(even["median"], 3.)
        self.assertEqual(even["mad"], 1.)
        self.assertIsNone(fit_gate({"a": [1, 1]}, 1, (16, 16))["cut"])
        for invalid in ({}, {"a": []}, {"a": [float("nan")]}, {"a": [17]}):
            with self.assertRaises(ValueError):
                fit_gate(invalid, 1, (16, 16))

    def test_guardrails_and_single_branch(self):
        q, r = [features(taps=()) for _ in range(2)]
        run = Routes(q, [r])
        run.route("ub", 64)
        self.assertFalse({"maps", "residual"}.intersection(vars(_fields(run))))
        run.route("lf", 64)
        self.assertIn("residual", vars(_fields(run)))
        self.assertNotIn("maps", vars(_fields(run)))
        with self.assertRaisesRegex(ValueError, "h8"):
            gate_score(run)
        fit = fit_gate({"a": [1, 2]}, 1, (16, 16))
        with self.assertRaisesRegex(ValueError, "support count"):
            route("r69-2s", q, [r], 64, gate=fit)
        for bad in (None, fit_gate({"a": [1, 1]}, 1, (16, 16)), dict(fit, cut=0.),
                    fit_gate({"a": [1, 2]}, 2, (16, 16)), fit_gate({"a": [1, 2]}, 1, (24, 24))):
            with self.assertRaises(ValueError):
                route("r69-1s", q, [r], 64, gate=bad)

    def test_parity(self):
        for edge, shot, k in ((16, 1, 64), (24, 2, 72)):
            with self.subTest(edge=edge, shot=shot):
                self._compare(edge, shot, k)

    def _compare(self, edge, shot, k):
        q = features(edge)
        refs = [features(edge) for _ in range(shot)]
        run = Routes(q, refs)
        score = gate_score(run)
        fields = _fields(run)
        from e007 import features as f, select as other
        n = edge**2
        # Independent E007 stable-neighbor implementation and residual profile.
        query = f.normalize(q["z"])
        bank = f.unit_rows(torch.cat([r["z"] for r in refs]))
        anomaly, _, ids = f.stable_neighbors(query, bank, k=10)
        residual_dist, residual_gram, _ = f.residual_profile(query, bank, ids, 10)
        np.testing.assert_array_equal(residual_gram, fields.residual)
        maps = [anomaly]
        for t in TAPS:
            key = f"h{t}"
            raw = torch.stack([r[key].flatten(0, 1) for r in refs])
            medoid, _ = fields.subset.compact(raw, "typical")
            maps.append(f.patch_scores(q[key].flatten(0, 1), medoid.flatten(0, 1), n)[0])
        matrix = torch.stack(maps).numpy()
        np.testing.assert_array_equal(matrix, fields.maps)
        best = np.sort(matrix.astype(np.float64).sum(0))[-2:].sum()
        self.assertEqual(score, best)
        if edge == 24:
            for threshold, expected in [(score, "ub"), (score + 1e-6, "lf")]:
                _, branch, signals = legacy_classifier()(matrix, threshold)
                self.assertEqual(branch, expected)
                self.assertEqual(signals["pool"], score*8)
        gram = (query @ query.T).numpy()
        with tempfile.TemporaryDirectory() as tmp:
            previous = other.R
            try:
                other.R = Path(tmp)
                for name, weight, residual in (("lf", 2., residual_dist), ("ub", 8., None)):
                    order, _ = other.trajectory(edge, edge, 1-gram, gram, anomaly.numpy(),
                                                k=k, lam=weight, beta=np.full(k, 0.1, np.float32),
                                                residual_distance=residual)
                    self.assertEqual(order.tolist(), fields.order(name, k))
                    picked = run.route(name, k)
                    self.assertEqual(sorted(order.tolist()), picked["idx"].tolist())
                    self.assertTrue(torch.equal(picked["z"], q["z"][picked["idx"]]))
            finally:
                other.R = previous
        for samples, expected in (([0., 1., 2.], "ub"), ([12., 13., 14.], "lf")):
            run.gate = json.loads(json.dumps(fit_gate({"product": samples}, shot, run.hw)))
            routed = run.route(f"r69-{shot}s", k)
            self.assertEqual(routed["meta"]["branch"], expected)
            self.assertEqual(routed["meta"]["F"], score)
            self.assertEqual(routed["meta"]["gate_sha256"], run.gate["sha256"])
            self.assertTrue(torch.equal(routed["idx"], run.route(expected, k)["idx"]))


if __name__ == "__main__":
    unittest.main()
