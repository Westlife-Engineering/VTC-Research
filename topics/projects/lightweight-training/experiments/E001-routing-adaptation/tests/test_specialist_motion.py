"""Synthetic checks only. Never open a training or evaluation file."""
from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from lt import specialist_motion as sm


def gram(rows):
    x = torch.tensor(rows, dtype=torch.float64)
    return x @ x.T


class MotionTests(unittest.TestCase):
    def test_rate_changes_only_length(self):
        g = gram([[2], [1], [2], [1]])
        raw, unit = sm.contrasts(g)
        self.assertAlmostEqual(raw["lr"], .1)
        self.assertAlmostEqual(raw["lr_norm"], .5)
        self.assertAlmostEqual(unit["common"], 1.)
        self.assertAlmostEqual(unit["lr"], 0.)
        pair = sm.edge(g, "lr", 0, 1, 24, 24)
        self.assertEqual((pair["cosine"], pair["distance"], pair["angle_fraction"]), (1., 1., 0.))
        self.assertIsNone(sm.edge(g, "route", 0, 2, 24, 24)["angle_fraction"])

    def test_route_changes_only_angle(self):
        g = gram([[1, 0], [1, 0], [0, 1], [0, 1]])
        for row in sm.contrasts(g):
            self.assertAlmostEqual(row["route"], .5)
            self.assertAlmostEqual(row["lr"] + row["interaction"], 0.)
        pair = sm.edge(g, "route", 0, 2, 48, 48)
        self.assertAlmostEqual(pair["distance"], 2**.5)
        self.assertEqual((pair["left"], pair["right"], pair["angle_fraction"]),
                         ("wide_base", "div_base", 1.))

    def test_pure_interaction(self):
        for row in sm.contrasts(gram([[1], [-1], [-1], [1]])):
            self.assertAlmostEqual(row["interaction"], 1.)

    def test_nonorthogonal_effects_and_module_sum(self):
        x = torch.tensor([[1, 2], [3, 2], [2, 4], [-5, -2]], dtype=torch.float64)
        g = sm.grams({"up": x[:, :1], "down": x[:, 1:]})
        self.assertTrue(torch.equal(g["all"], x @ x.T))
        for row, values in zip(sm.contrasts(g["all"]), (x, torch.nn.functional.normalize(x)), strict=True):
            a, b, c, d = values
            expected = ((a+b+c+d), (a+b-c-d), (a-b+c-d), (a-b-c+d))
            for key, vec in zip(sm.EFFECTS, expected, strict=True):
                self.assertAlmostEqual(row[key+"_norm"], vec.norm().item()/4)

    def test_undefined_direction(self):
        for v in (0., float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "undefined"):
                list(sm.contrasts(gram([[v], [1], [1], [1]])))

    def test_reject_bad_receipt_and_untrusted_bytes(self):
        with patch.object(Path, "read_bytes", return_value=b"changed"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                sm.receipt()
            report = dict(runs=[dict(run="stub")], saved={"0": dict(run="stub", file="bad")})
            with patch.object(torch, "load") as loader:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    sm.snapshot(report, 0, {})
                loader.assert_not_called()

    def test_reject_different_start(self):
        parents = {p: dict(saved={"384": dict(weights=a)}) for a, p in sm.PARENTS.items()}
        reports = {}
        for a in sm.PARENTS:
            for r, m in sm.CELLS:
                label = f"A13-{a}-{r}-{m}"
                reports[label] = dict(arch=a, route=r, label=label, lr=sm.LR[m], references="same",
                                      saved={"0": dict(model=a)})
        reports["A13-t320-div-slow"]["saved"]["0"]["model"] = "wrong"
        data = json.dumps(dict(version="specialist-v1", parents=parents, reports=reports)).encode()
        summary = json.dumps(dict(version="specialist-v1", preflight=False,
                                  result=sha256(data).hexdigest())).encode()
        with patch.object(sm, "SUMMARY", sha256(summary).hexdigest()), \
             patch.object(Path, "read_bytes", side_effect=[summary, data]):
            with self.assertRaisesRegex(ValueError, "initial"):
                sm.receipt()


if __name__ == "__main__":
    unittest.main()
