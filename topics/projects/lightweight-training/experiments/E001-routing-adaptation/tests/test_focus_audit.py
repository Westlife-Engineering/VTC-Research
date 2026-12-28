import unittest

import numpy as np
import torch

from lt import focus_audit as audit
from lt.mass import focus_weights


class FocusAuditTest(unittest.TestCase):
    def test_permutations_with_ties(self):
        d = torch.tensor([.2, .2, .7, .8, .3, .3, .3, .5])
        idx = torch.arange(len(d))
        masses = {name: [float(g)]*len(d) for g, name in audit.CTRL.items()}
        for m in audit.MODES:
            for g in audit.CTRL:
                key = m+str(g)
                masses[key] = (g*focus_weights(d, idx, key)).tolist()
        audit.verify(masses, d.numpy())
        masses["reverse1"] = masses["roll1"]
        with self.assertRaisesRegex(ValueError, "permutation"):
            audit.verify(masses, d.numpy())

    def test_quantization_can_merge_peaks(self):
        p = audit.profile([0, 15, 31], [2., 1.9999, 1.])
        self.assertEqual(p["fp32_n"], 1)
        self.assertEqual(p["fp32_pointer"], "upper-left")
        self.assertEqual(p["n_peaks"], 2)
        self.assertIsNone(p["pointer"])
        self.assertGreater(p["max_log_error"], 0.)
        same = audit.profile([0, 1, 252], [2., 1.9999, 1.])
        self.assertEqual(same["pointer"], "upper-left")
        self.assertAlmostEqual(audit.profile([0, 1, 2], [1.]*3)["effective"], 3.)

    def test_direction_and_reversal(self):
        old, new, truth, _ = audit.QUADS
        self.assertEqual(audit.relation(old, new, truth), "wrong_to_wrong")
        self.assertEqual(audit.relation(old, new, old), "true_to_wrong")
        self.assertEqual(audit.relation(old, new, new), "wrong_to_true")
        self.assertEqual(audit.relation(old, old, old), "same_true")
        self.assertEqual(audit.relation(None, new, new), "ambiguous")
        a = dict(raw=old, forced=old, scores=dict(zip(audit.QUADS, (5, 1, 2, 0))),
                 alarm=True, vis_gap=1, loc_gap=1)
        b = dict(a, raw=audit.NONE, forced=new, scores=dict(zip(audit.QUADS, (2, 3, 1, 0))))
        u, v = audit.paired(a, b, truth, old, new)
        self.assertFalse(u["raw_switch"] or v["raw_switch"])
        self.assertTrue(v["forced_switch"] and not u["forced_switch"])
        self.assertEqual(v["target_minus_source"]-u["target_minus_source"], 5)
        self.assertFalse(u["forced"] or v["forced"])
        x, y = audit.paired(b, a, truth, old, new)
        self.assertTrue(x["forced_switch"] and not y["forced_switch"])

    def test_layout_drift(self):
        idx = list(range(16))
        m = dict(policy="zero", query=[1.]*16, reference=1., scope="all")
        slot = dict(idx=idx, feature_sha256="a", sources=[[i] for i in idx],
                    meta=dict(name="wide", k=16, hw=[16, 16], multiplicity=m))
        trace = dict(slots=[{}, slot], view_id="a", route="wide__zero", positions=["x"])
        values = audit.defaultdict(dict)
        audit.layout(trace, 16, "m512", values)
        with self.assertRaisesRegex(ValueError, "base input"):
            audit.layout(dict(trace, positions=["y"]), 16, "m512", values)
        m["scope"] = "tail"
        with self.assertRaisesRegex(ValueError, "bias scope"):
            audit.layout(trace, 16, "m512", values)

    def test_movement_gain_interaction(self):
        left, right, truth, _ = audit.QUADS
        rows = [dict(view_id=i, group_id=i, category=str(i), loc=truth, visibility="visible", mask_pixels=1)
                for i in (0, 1)]
        a = dict(raw=left, forced=left, scores=dict(zip(audit.QUADS, (2, 0, 1, 0))),
                 alarm=True, vis_gap=1, loc_gap=1, tie=False)
        b = dict(a, raw=right, forced=right, scores=dict(zip(audit.QUADS, (0, 2, 1, 0))))
        profiles, answers = {}, {}
        for g, ctrl in audit.CTRL.items():
            for mode in (ctrl, *[m+str(g) for m in audit.MODES]):
                dest = mode.startswith("roll")
                values = audit.profile([1, 15], [1., 2.] if dest else [2., 1.])
                for i in range(2):
                    profiles[16, i, mode] = dict(**values, panel="dev1", wide_pointer=left, k=16, policy=mode)
                answers[16, "m512", mode] = {i: (b if mode=="roll4" else a) for i in range(2)}
        tables = audit.summarize({"dev1": rows}, profiles, answers, 20, 42)
        moved, = [r for r in tables["interaction"] if r["mode"] == "roll" and
                  r["subset"] == "moved" and r["metric"] == "target_minus_source"]
        self.assertEqual((moved["before"], moved["after"], moved["delta"]), (0, 4, 4))
        exact, = [r for r in tables["paired"] if r["mode"] == "roll" and r["mean"]==4 and
                  r["subset"] == "wrong_to_wrong" and r["metric"] == "raw_switch"]
        self.assertEqual((exact["up"], exact["down"], exact["n"]), (2, 0, 2))

    def test_clipping(self):
        d = torch.zeros(256)
        d[:2] = torch.tensor([.8, .9])
        idx = torch.arange(16)
        mass = focus_weights(d, idx, "focus1")
        self.assertEqual(audit.peaks(idx.tolist(), d[idx].numpy())[0], "1")
        self.assertEqual(audit.profile(idx.tolist(), mass.tolist())["fp32_peaks"], "0 1")


if __name__ == "__main__":
    unittest.main()
