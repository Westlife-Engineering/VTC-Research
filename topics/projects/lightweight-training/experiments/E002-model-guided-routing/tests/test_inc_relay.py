"""CPU causal toy and independent record checks. No data, GPU or model assets required."""
from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch

from e002 import inc_relay as replay
from e002 import inc_relay_check as audit


class Layer(torch.nn.Module):
    def forward(self, x):
        return x.cumsum(dim=1)


class RelayTest(unittest.TestCase):
    def setUp(self):
        self.lm = SimpleNamespace(text=SimpleNamespace(layers=[Layer(), Layer(), Layer()]))
        self.slot = torch.tensor([1])

    def call(self, raw, cmp, slot=None, donor=None):
        x = torch.tensor([raw, cmp, 0.]).reshape(1, 3, 1)
        p = SimpleNamespace(embeds=x)
        with replay.layer_io(self.lm, p, self.slot if slot is None else slot, donor) as info:
            for layer in self.lm.text.layers:
                x = layer(x)
            for layer in self.lm.text.layers:
                self.assertEqual(layer(torch.ones(1, 1, 1)).item(), 1.)
        self.assertTrue(all(not layer._forward_pre_hooks for layer in self.lm.text.layers))
        self.assertEqual(info["decode_steps"], 1)
        return x.flatten().tolist(), info

    def test_causal_relay(self):
        normal, n = self.call(0., 0.)
        visible, v = self.call(1., 0.)
        self.assertEqual((normal, visible), ([0, 0, 0], [1, 3, 6]))
        identity, info = self.call(1., 0., donor=v["trace"])
        self.assertEqual(identity, visible)
        self.assertEqual(info["changed"], [0, 0, 0])
        mixed, info = self.call(0., 0., donor=v["trace"])
        self.assertEqual(mixed, [0, 2, 3])
        self.assertEqual(info["changed"], [0, 1, 1])
        self.assertEqual(self.call(1., 0., donor=n["trace"])[0], [1, 1, 3])

    def test_negative_and_cleanup(self):
        raw = torch.tensor([0])
        _, bank = self.call(0., 1., raw)
        out, info = self.call(0., 0., raw, bank["trace"])
        self.assertEqual(out, [0, 0, 0])
        self.assertFalse(any(info["changed"]))
        with self.assertRaisesRegex(ValueError, "incompatible donor"):
            self.call(0., 1., raw, [torch.zeros(2, 1)] * 3)
        self.assertTrue(all(not layer._forward_pre_hooks for layer in self.lm.text.layers))


def toy_rows():
    pair = dict(pair_id="p", normal=dict(view_id="N"), visible=dict(view_id="V", area_bin="tiny"), support=dict(R1="s"))
    rows = {}
    for setting in replay.SETTINGS:
        slot, path = setting.split(":")
        receiver, _, donor = path.partition("<-")
        a, b = receiver
        intervention = dict(decode_steps=0, layers=28)
        if donor:
            change = [int(donor[1] != b)] + [int(slot == "cmp" and receiver != donor)] * 27
            if slot == "raw":
                change = [0]*28
            intervention.update(changed=change, max_abs=list(change))
        lo, hi = dict(entry=(700, 1376), cmp=(1276, 1376), raw=(700, 1276))[slot]
        rows[setting] = dict(pair_id="p", setting=setting, status="passed", key=["p", setting], views=dict(N="N", V="V"),
                             role=replay.SIDES[a], question_id=a+"::binary", kind="binary", truth_letter="No",
                             product="toy", view_id=a, camera="C1", test="inc-relay", support="R1", ref_view="s",
                             area_visible="tiny", query_start=700, reference_sha256="ref", pos_sha256="pos",
                             body_sha256="body", input_sha256=dict(raw=a, cmp=b), intervention=intervention,
                             selection=dict(slot=slot, receiver=receiver, donor=donor or None, start=lo, end=hi),
                             input=dict(rows_query=676, rows_ref=676, length=1400),
                             answer=dict(steps=1, ids=[audit.NO], first_token=audit.NO, library_token=audit.NO,
                                         text="No.", decode_ok=True, bf16_tie=False, first_in_candidates=True),
                             scores=dict(Yes=-0.69314718056, No=-0.69314718056), margin=0.)
    return pair, rows, {s+"::binary": rows["entry:"+s+s] for s in "NV"}


class RecordTest(unittest.TestCase):
    def test_fixed_input_and_causal_controls(self):
        pair, rows, parents = toy_rows()
        audit.check_pair(pair, rows, parents)
        self.assertEqual(set(audit.details(rows)), {"entry", "natural", "fixedN", "fixedV"})
        rows["cmp:NN<-VN"]["intervention"].update(changed=[1]*28, max_abs=[1.]*28)
        with self.assertRaisesRegex(ValueError, "first-layer"):
            audit.check_pair(pair, rows, parents)
        pair, rows, parents = toy_rows()
        rows["raw:NN<-NV"]["intervention"].update(changed=[0]+[1]*27, max_abs=[0]+[1.]*27)
        with self.assertRaisesRegex(ValueError, "negative control"):
            audit.check_pair(pair, rows, parents)

    def test_effects(self):
        out = audit.effects([dict(margin=x) for x in (0, 2, 4, 8)])
        self.assertEqual((out["raw_mean"], out["cmp_mean"], out["interaction"]), (5, 3, 2))
        self.assertEqual(out["D"], out["raw_mean"] + out["cmp_mean"])
        self.assertEqual(out["D_cross"], out["raw_mean"] - out["cmp_mean"])


if __name__ == "__main__":
    unittest.main()
