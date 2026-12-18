"""CPU checks for the P25 cross-grid extension and geometry receipts."""

import hashlib
import json
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from common6 import digest
from extension import cross_routes, design
from extension.residual_scale import rs_routes as rs
import features6


class ResidualScaleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(2510)
        rows = rs.CELLS
        x = F.normalize(torch.randn(rows, 17, generator=rng), dim=1)
        bank = F.normalize(torch.randn(1100, 17, generator=rng), dim=1)
        x[0].zero_()
        x[0, 0] = 1
        bank[:10] = x[0]
        a0, _, indices = features6.stable_neighbors(x, bank, k=1024)
        cls.inputs = (x, bank, indices, a0)
        cls.evidence = rs.geometry(*cls.inputs)

    def test_inventory(self):
        inv = rs.inventory()
        self.assertEqual(inv, json.loads(json.dumps(inv, allow_nan=False)))
        self.assertEqual(rs.ARMS, tuple(f"RS{i:03d}" for i in range(71)))
        self.assertEqual(inv["arm_order"], list(rs.ARMS))
        self.assertEqual(inv["anchor_order"], list(rs.ANCHORS))
        self.assertEqual(inv["arms"]["RS000"], dict(d="res", a="base", b="off", c="base",
                                                    lam=0.0, strength=0.0))
        expected_anchors = {}
        for lam in (2, 4, 8):
            for b, c in design.STATES:
                name = design.CELLS["res", "base", lam, b, c]
                expected_anchors[name] = (design.NEW | design.MATCH)[name]
        self.assertEqual(len(inv["anchors"]), 15)
        self.assertEqual(tuple(inv["anchors"]), tuple(expected_anchors))
        self.assertEqual(inv["anchors"], expected_anchors)
        positive_lambdas = (1/256, 1/16, 1/4, 1/2, 1, 1.5, 3, 6, 12, 16, 32, 128, 1024, 16384)
        for i, (b, c) in enumerate(design.STATES):
            for j, lam in enumerate(positive_lambdas):
                arm_id = f"RS{1 + i*len(positive_lambdas) + j:03d}"
                self.assertEqual(inv["arms"][arm_id],
                                 dict(d="res", a="base", b=b, c=c, lam=lam, strength=design.S[b]))

    def test_exact_geometry_against_cross_inputs(self):
        x, bank, indices, a0 = self.inputs
        wire = json.loads(json.dumps(self.evidence, allow_nan=False, sort_keys=True))
        decoded = rs.verify_geometry(wire, *self.inputs)
        residual = x - sum((bank[indices[:, j]] for j in range(10)), torch.zeros_like(x)) / 10
        norm = residual.norm(dim=1, keepdim=True)
        unit = torch.where(norm < 1e-8, x, residual / norm.clamp_min(1e-8))
        for key, expected in (("gram", x @ x.T), ("residual_gram", unit @ unit.T), ("a0", a0)):
            self.assertEqual(decoded[key].dtype, np.float32)
            self.assertFalse(decoded[key].flags.writeable)
            self.assertEqual(decoded[key].tobytes(), expected.numpy().tobytes())
        self.assertEqual(decoded["top1024"], hashlib.sha256(indices.to(torch.int32).numpy()).hexdigest())
        self.assertEqual(decoded["small_residual_fallback_cells"], 1)

    def test_all_86_trajectories_and_diagnostics_match_original_select(self):
        x, bank, indices, a0 = self.inputs
        inv = rs.inventory()
        specs = inv["arms"] | inv["anchors"]
        reference_orders, reference_diagnostics = cross_routes.select(
            x=x, bank=bank, indices=indices, a0=a0, sim=x @ x.T,
            a16=a0, ref16=a0, a24=a0, specs=specs,
        )
        orders, diagnostics = rs.choose(self.evidence)
        self.assertEqual(tuple(orders), rs.ARMS + rs.ANCHORS)
        self.assertEqual(tuple(diagnostics), rs.ARMS + rs.ANCHORS)
        self.assertEqual(diagnostics, reference_diagnostics)
        json.dumps(diagnostics, allow_nan=False)
        for name in orders:
            with self.subTest(arm=name):
                self.assertEqual(orders[name].dtype, np.int64)
                self.assertEqual(orders[name].shape, (192,))
                self.assertEqual(len(set(orders[name])), 192)
                np.testing.assert_array_equal(orders[name], reference_orders[name])

    def test_lossless_symmetry_and_general_matrix_paths(self):
        gram = np.eye(rs.CELLS, dtype=np.float32)
        symmetric = rs._pack_array(gram)
        self.assertEqual(symmetric["format"], rs.TRIANGLE)
        self.assertEqual(rs._unpack_array(symmetric, gram.shape, "gram").tobytes(), gram.tobytes())
        gram[0, 1] = -0.0
        gram[2, 0] = 0.25
        general = rs._pack_array(gram)
        self.assertEqual(general["format"], rs.FULL)
        self.assertEqual(rs._unpack_array(general, gram.shape, "gram").tobytes(), gram.tobytes())

    def test_receipt_rejects_metadata_and_array_tampering(self):
        tampered = {**self.evidence, "small_residual_fallback_cells": 0}
        with self.assertRaisesRegex(ValueError, "receipt digest"):
            rs.decode_geometry(tampered)
        tampered = {k: v for k, v in self.evidence.items() if k != "sha256"}
        tampered["gram"] = {**tampered["gram"], "sha256": "0" * 64}
        tampered["sha256"] = digest(tampered)
        with self.assertRaisesRegex(ValueError, "raw FP32 geometry"):
            rs.decode_geometry(tampered)

    def test_same_device_replay_checks_neighbor_order_and_a0(self):
        x, bank, indices, a0 = self.inputs
        reordered = indices.clone()
        reordered[0, -2:] = reordered[0, -2:].flip(0)
        with self.assertRaisesRegex(ValueError, "same-device replay differs in top1024"):
            rs.verify_geometry(self.evidence, x, bank, reordered, a0)
        changed_a0 = a0.clone()
        changed_a0[0] = 0.01
        with self.assertRaisesRegex(ValueError, "same-device replay differs in a0"):
            rs.verify_geometry(self.evidence, x, bank, indices, changed_a0)
        with self.assertRaisesRegex(ValueError, "canonical int64 top 1024"):
            rs.geometry(x, bank, indices[:, :20], a0)


if __name__ == "__main__":
    unittest.main()
