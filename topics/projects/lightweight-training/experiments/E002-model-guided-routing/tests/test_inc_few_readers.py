"""Synthetic CPU checks. No weight, data, or GPU access."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from e002 import inc_few_readers as few


class TestReaders(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(43524)
        rand = lambda n: torch.randn(4, n, 8, generator=gen)
        self.q, self.k, self.v = rand(84), rand(45), rand(45)
        self.bank = rand(576), rand(576)
        self.rows = torch.tensor([33, 35, 39, 43])
        self.scale = .2

    def test_dense_equivalence(self):
        for bank in (None, self.bank):
            delta, p0, p1, err = few.correction(self.q, self.k, self.v, self.rows, self.scale, bank)
            self.assertLess(float(err), 1e-5)
            for j, r in enumerate(self.rows.tolist()):
                def row(full):
                    k, v = self.k[:, :r+1], self.v[:, :r+1]
                    if full:
                        fk, fv = bank if bank is not None else (x[:, 15:31].repeat_interleave(36, 1) for x in (k, v))
                        k = torch.cat((k[:, :15], fk, k[:, 31:]), 1)
                        v = torch.cat((v[:, :15], fv, v[:, 31:]), 1)
                    logits = torch.einsum("hd,hnd->hn", self.q[:, r].double(), k.double())*self.scale
                    probs = logits.softmax(-1)
                    return (probs.unsqueeze(-1)*v.double()).sum(1), probs[:, 15:591 if full else 31].sum(1)
                before, ref0 = row(False)
                after, ref1 = row(True)
                for got, want in [(delta[:, j], after-before), (p0[:, j], ref0), (p1[:, j], ref1)]:
                    torch.testing.assert_close(got, want.float(), rtol=1e-5, atol=1e-6)

    def test_noop_and_future(self):
        args = (self.q, self.k, self.v, self.rows, self.scale)
        self.assertFalse(few.correction(*args, odds=1.)[0].any())
        for bank in (None, self.bank):
            a = few.correction(*args, bank)
            k = self.k.clone()
            k[:, 44] = 1e5
            b = few.correction(self.q, k, self.v, self.rows, self.scale, bank)
            for x, y in zip(a, b):
                self.assertTrue(torch.equal(x, y))

    def test_selection(self):
        scores = torch.zeros(576)
        scores[[1, 3, 8, 24]] = 2
        entry = dict(cells=list(range(11))+[24], high=[1, 3, 8, 11], low=[6, 7, 9, 10], blind=[0, 4, 8, 10])
        g = few.groups(scores, entry)
        for k in ("high", "low", "blind"):
            self.assertEqual(g[k], entry[k])
        self.assertEqual(g["all"], list(range(12)))
        with self.assertRaises(AssertionError):
            few.groups(scores, dict(entry, low=[0, 1, 2, 3]))

    def test_hook_and_restoration(self):
        ids = torch.zeros(1, 1208, dtype=torch.long)
        ids[0, 591:593] = torch.tensor([few.VISION_END, few.VISION_START])
        pack = SimpleNamespace(ref_rows=torch.arange(15, 31), query_rows=torch.arange(33, 45),
                               input_ids=ids, pred_row=83)
        q, k, v = [x.bfloat16()[None] for x in (self.q, self.q[:2], self.q[:2])]
        module = SimpleNamespace(layer_idx=0, num_key_value_groups=2)
        stock = lambda *args: (q.transpose(1, 2), None)
        engine = few.engine
        table = {engine.ATTENTION_NAME: stock}
        offsets = (self.rows-33).tolist()
        prefix = dict(data=[(k.repeat(1, 1, 8, 1), v.repeat(1, 1, 8, 1))]*28, full_hash="h", prefix=["a", "b"])
        with patch.object(engine, "_attention", stock), patch.object(engine, "ALL_ATTENTION_FUNCTIONS", table):
            for arm, bank in [(few.BASE, None), ("bank.high", prefix), ("odds.high", None)]:
                with few.intervene(pack, arm, offsets, bank) as info:
                    for i in range(28):
                        module.layer_idx = i
                        out, _ = table[engine.ATTENTION_NAME](module, q, k, v, scaling=.2)
                    changed = (out != q.transpose(1, 2)).flatten(2).any(2)[0].nonzero().flatten().tolist()
                    self.assertEqual(changed, [] if arm == few.BASE else self.rows.tolist())
                self.assertEqual(len(info["layers"]), 28)
                self.assertIs(table[engine.ATTENTION_NAME], stock)
            with self.assertRaises(RuntimeError):
                with few.intervene(pack, few.BASE, offsets, None):
                    raise RuntimeError("stop")
            self.assertIs(table[engine.ATTENTION_NAME], stock)


if __name__ == "__main__":
    unittest.main()
