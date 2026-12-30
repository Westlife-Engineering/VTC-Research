"""R8 CPU checks. Synthetic hook callbacks only, no model weights or data."""
from __future__ import annotations

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from e002 import inc_prefix as worker, inc_prefix_check as audit


class HookPoint:
    """Exercise the actual layer_io hook registration and cleanup protocol."""

    def register_forward_pre_hook(self, callback):
        self.callback = callback
        return SimpleNamespace(remove=lambda: delattr(self, "callback"))


def fixture(suffix):
    cells = torch.arange(0, 576, 24)
    idx = torch.arange(576).view(24,24)[::3,::3].flatten()
    packs = {}
    for a, anchors in (("S", idx), ("F", torch.arange(576))):
        pos = audit.positions(anchors, cells)
        rr = torch.arange(15,15+len(anchors))
        qq = torch.arange(17+len(anchors),41+len(anchors))
        values = torch.zeros(1, pos.size(-1), 3, dtype=torch.bfloat16)
        values[0,rr] = 1.
        values[0,qq] = suffix
        packs[a] = SimpleNamespace(ref_rows=rr, query_rows=qq, pos=pos, embeds=values)
    return packs,idx


def simulate(lm, packed, q, selection, variant, support):
    del variant, support, selection
    h = packed.embeds
    for layer in lm.text.layers:
        new = layer.callback(layer, (h,))
        if new is not None:
            h, = new
        # Deterministic causal updates. The number of preceding physical rows matters.
        h = (h.float()*.75 + h.float().cumsum(1)/1024).bfloat16()
    for layer in lm.text.layers:
        layer.callback(layer, (h[:,-1:],))
    return dict(answer=dict(ids=[2,3], text="synthetic", steps=2, first_token=2, library_token=2,
                            bf16_tie=False, decode_ok=True),
                scores={"synthetic":float(h[0,-1,0])}, margin=float(h[0,-1,0]), body_sha256="synthetic",
                input=dict(length=h.size(1), rows_ref=len(packed.ref_rows), rows_query=24))


def collect(cache, qid, value, corrupt=False):
    pts = [HookPoint() for _ in range(28)]
    host = SimpleNamespace(lm=SimpleNamespace(text=SimpleNamespace(layers=pts)))
    packs, idx = fixture(value)
    if corrupt:
        for pack in packs.values():
            pack.embeds[0,15] = 0
    sel = {a: dict(row_hashes=["synthetic"]) for a in packs}
    with patch.object(worker, "answer_record", simulate):
        rows = worker.measure(host, dict(question_id=qid), packs, sel, idx, cache, Mock(), "synthetic")
    if any(hasattr(p, "callback") for p in pts):
        raise AssertionError("stale hook")
    return rows


class TestPrefix(unittest.TestCase):
    def test_two_templates(self):
        packs, idx = fixture(1)
        s, f = packs["S"], packs["F"]
        self.assertEqual(s.pos.shape, (3,1,144))
        self.assertEqual(f.pos.shape, (3,1,656))
        self.assertEqual(idx[:9].tolist(), [0,3,6,9,12,15,18,21,72])
        self.assertTrue(torch.equal(f.pos[:,:,f.ref_rows[idx]], s.pos[:,:,s.ref_rows]))
        self.assertTrue(torch.equal(f.pos[:,:,591:], s.pos[:,:,79:]))
        self.assertEqual(s.pos[:,:,-1].flatten().tolist(), [103]*3)

    def test_reference_across_suffixes_and_both_donors(self):
        cache = {}
        x = collect(cache, "one", 1)
        y = collect(cache, "two", 2)
        for group in (x,y):
            self.assertEqual(set(group), set(worker.ARMS))
            audit.trajectory(group, "one")
            self.assertEqual(group["Cache"]["input"]["length"], 144)
            self.assertIsNone(group["Cache"]["intervention"]["Q"])
            self.assertEqual(group["S"]["scores"], group["SS"]["scores"])
        self.assertEqual(cache["trace"].shape, (28,64,3))
        self.assertEqual(x["F"]["intervention"]["R"], y["F"]["intervention"]["R"])
        self.assertNotEqual(x["F"]["intervention"]["Q"], y["F"]["intervention"]["Q"])
        with self.assertRaisesRegex(ValueError, "suffix"):
            collect(cache, "three", 2, corrupt=True)

    def test_reject_bad_replay(self):
        x = collect({}, "a", 1)
        for arm, key, bad in (("Cache","Q","unexpected"), ("SF","Q",x["S"]["intervention"]["Q"]),
                              ("SS","changed",[1]*28), ("FS","decode_steps",3), ("FF","layers",27)):
            y = copy.deepcopy(x)
            y[arm]["intervention"][key] = bad
            with self.assertRaises(ValueError):
                audit.trajectory(y, "a")
        x["SS"]["scores"]["synthetic"] += 1
        with self.assertRaisesRegex(ValueError, "SS mismatch"):
            audit.trajectory(x, "a")

    def test_contrasts(self):
        x = {"S":3., "F":13., "Cache":7., worker.BASE:2., "SS":3., "SF":4., "FS":6., "FF":10.}
        z = audit.contrasts(x)
        self.assertEqual((z["R_mean"], z["Q_mean"], z["interaction"]), (4.5,2.5,3.))
        self.assertEqual(z["F-S"], z["F-Cache"]+z["Cache-S"])
        self.assertEqual(z["FF-F"], -3.)


if __name__ == "__main__":
    unittest.main()
