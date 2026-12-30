"""No checkpoint, feature cache or accelerator needed."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from e002 import inc_cascade as c
from e002 import inc_search


class Text(nn.Module):
    def forward(self, inputs_embeds):
        return inputs_embeds


class Tower(nn.Module):
    def __init__(self, raster, order):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Identity() for _ in range(32))
        self.merger = nn.Identity()
        self.states = raster[order].reshape(2304, 1280)

    def forward(self, x, grid_thw):
        h = self.states
        for block in self.blocks:
            h = block(h)
        return self.merger(torch.zeros(576, 3584, dtype=h.dtype))


class Cascade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = torch.Generator().manual_seed(114)
        order = torch.randperm(576, generator=rng)
        raster = torch.randn(576, 4, 1280, generator=rng).bfloat16()
        cls.ref = {"h16": raster, "h24": raster, "z": torch.ones(576, 3584).bfloat16()}
        cls.pixels = (torch.zeros(2304, 1176).bfloat16(), torch.tensor([[1, 48, 48]]))
        cls.host = SimpleNamespace(vi=Tower(raster, order), inverse=order.argsort(),
            lm=SimpleNamespace(text=Text(), model=SimpleNamespace(lm_head=nn.Identity())))

    def test_exit_continue_and_restore(self):
        host = self.host
        with c.monitor(host) as trace:
            z, first, measured = c.query(host, self.pixels, self.ref, 0.1)
        c.check_trace(trace, 16, [])
        self.assertIsNone(z)
        self.assertEqual(list(first), [16])
        self.assertLess(abs(measured["g16"]["score"]), 1e-5)
        self.assertLess(float(first[16]["dev"].abs().max()), 1e-5)
        with c.monitor(host) as trace:
            z, both, measurements = c.query(host, self.pixels, self.ref, measured["g16"]["score"])
        c.check_trace(trace, 32, [])
        self.assertEqual(list(both), [16, 24])
        self.assertEqual(measurements["g16"], measured["g16"])
        self.assertEqual(measurements["g24"], measured["g16"])
        self.assertEqual(z.shape, (576, 3584))
        for a in first[16]:
            self.assertTrue(torch.equal(first[16][a], both[16][a]))
        self.assertFalse(any(m._forward_hooks or m._forward_pre_hooks for m in host.vi.modules()))

    def test_unrelated_error_propagates(self):
        with self.assertRaisesRegex(RuntimeError, "broken"):
            with patch.object(c, "measure", side_effect=RuntimeError("broken")), c.monitor(self.host):
                c.query(self.host, self.pixels, self.ref, 0.5)
        self.assertFalse(any(m._forward_hooks or m._forward_pre_hooks for m in self.host.vi.modules()))

    def test_text_only_after_gate(self):
        def ask(host, inputs, question, support):
            self.assertEqual([len(x) for x in inputs[:4]], [16,16,12,12])
            for n in (80,1):
                host.lm.model.lm_head(host.lm.text(inputs_embeds=torch.zeros(1,n,1)))
            return dict(margin=0., kind=question, input=dict(length=80), answer=dict(steps=2))

        for med, cut, available, requested, answered in (
                (1., -1., True, [], []),
                (-1., 1., True, ["binary"], ["binary"]),
                (-1., -1., False, ["binary","type"], ["binary"]),
                (-1., -1., True, ["binary","type"], ["binary","type"])):
            seen = []

            def question(kind):
                seen.append(kind)
                return kind if kind == "binary" or available else None

            rule = dict(g16_median=med, cuts=dict(original_t10=cut, retarget_t10=-10.),
                        means=[0.,0.], sd=[1.,1.])
            with patch.object(c, "ask", side_effect=ask):
                record, _ = c.infer(self.host, self.pixels, self.ref, rule, "R1", question)
            self.assertEqual(seen, requested)
            self.assertEqual([a["kind"] for a in record["answers"]], answered)
            self.assertEqual(record["trace"]["text_lengths"], [80,1]*len(answered))
            self.assertEqual(record["verdict"] == "Yes", "type" in requested)
            self.assertEqual(record["quadrant"] is not None, "type" in requested)

    def test_cut_and_gate(self):
        x = np.linspace(-10., 10., 340)
        train = np.stack((x**2, x), axis=1)
        rule = c.fit_normal(train)
        self.assertEqual(rule["g16_median"], np.median(x))
        self.assertEqual(rule["stopped"], 170)
        score = ((train-train.mean(0))/train.std(0)).sum(-1)
        for target in (5, 10):
            offset = 340*target//100
            self.assertEqual(rule["cuts"]["original_t"+str(target)], sorted(score, reverse=True)[offset])
            self.assertEqual(rule["cuts"]["retarget_t"+str(target)], sorted(score[170:], reverse=True)[offset])
        self.assertFalse(any(c.decide(rule, None, -0.01)["alarms"].values()))
        rule.update(means=[0., 0.], sd=[1., 1.], g16_median=0.0)
        r = c.decide(rule, rule["cuts"]["original_t10"], 0.)
        self.assertFalse(r["early"])
        self.assertFalse(r["alarms"]["original_t10"])

    def test_match_direct(self):
        q, r = self.ref["h16"], self.ref["h16"].roll(90, 0)
        fields, summaries = c.measure(q, r, 24)
        cache = {k: torch.stack([v]*len(c.TAPS)) for k, v in fields.items()}
        g = inc_search.signal(cache, "g24")
        score, loc, cells = c.inc_direct.summarize(c.inc_direct.at(g), 4)
        self.assertEqual(summaries["g24"], dict(score=score, quadrant=loc, cells=cells.tolist()))


if __name__ == "__main__":
    unittest.main()
