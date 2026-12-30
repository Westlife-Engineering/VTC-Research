"""P-only conditional guidance. Synthetic CPU checks, no model or cache."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from e002 import inc_guided_read as w, inc_guided_read_check as check


class TestGuidedRead(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(83666)
        self.cells = [0, 1, 4, 10, 25, 44, 170, 328, 389, 420, 568, 575]
        self.pos = torch.stack([torch.randperm(2304, generator=gen)[:5] for _ in self.cells])
        self.pos[0] = torch.tensor([0, 1, 2, 3, 2303])
        self.maps = w.vote_maps(self.cells, self.pos)
        self.q, self.k, self.v = (torch.randn(4, 83, 8, generator=gen) for _ in range(3))
        self.rows = torch.arange(33, 45)

    def test_pools(self):
        self.assertEqual({s:a.tolist() for s,a in self.maps.items()}, check.reconstruct(self.cells, self.pos.tolist()))
        self.assertEqual(self.maps["match"][0, 0].item(), 4)
        self.assertEqual(self.maps["roll"][5, 15].item(), 1)
        self.assertEqual(self.maps["shift"][0, 10].item(), 4)
        self.assertEqual(self.maps["geo"][-1, 15].item(), 5)
        self.assertTrue(torch.equal(self.maps["roll"].sum(0), self.maps["match"].sum(0)))
        for i in (0, -1, 2304):
            bad = self.pos.clone()
            bad[0, 1] = i
            with self.assertRaises(AssertionError):
                w.vote_maps(self.cells, bad)

    def test_double_precision_oracle(self):
        q, k, v = [x.bfloat16() for x in (self.q, self.k[:, :45], self.v[:, :45])]
        for votes in self.maps.values():
            for odds in (1, 36):
                delta, stats, edited = w.correction(q,k,v,self.rows,.2,votes,odds)
                self.assertLess(max(float(t) for t in stats[3:9]), 2e-5)
                for j,r in enumerate(self.rows.tolist()):
                    logits = torch.einsum("hd,hnd->hn", q[:, r].double(), k[:, :r+1].double())*.2
                    original = logits.softmax(-1)
                    adjusted = original.clone()
                    adjusted[:, 15:31] *= odds
                    adjusted /= adjusted.sum(-1, keepdim=True)
                    ref = adjusted[:, 15:31]
                    mass = ref.sum(-1,keepdim=True)
                    ref *= votes[j]+1
                    ref *= mass/ref.sum(-1,keepdim=True)
                    expect = torch.einsum("hn,hnd->hd", adjusted-original, v[:, :r+1].double())
                    torch.testing.assert_close(delta[:,j], expect.float(), rtol=2e-5, atol=1e-6)
                    torch.testing.assert_close(edited[:,j,:r+1], adjusted.float(), rtol=2e-5, atol=1e-6)
                    self.assertFalse(edited[:,j,r+1:].any())

    def test_no_future_and_underflow(self):
        k, v = self.k[:,:45].clone(), self.v[:,:45].clone()
        q = self.q.clone()
        q[...,0] = 1
        k[:,15:31,0] = -1e5
        a, stats, _ = w.correction(q,k,v,self.rows,.2,self.maps["match"],36)
        self.assertTrue(torch.isfinite(torch.stack(stats)).all())
        self.assertEqual(float(stats[2]), 0)
        k[:,44] = 1e4
        v[:,44] = 1e5
        b, _, _ = w.correction(q,k,v,self.rows,.2,self.maps["match"],36)
        self.assertTrue(torch.equal(a[:,:11], b[:,:11]))

    def test_hook_and_checker(self):
        ids = torch.zeros(1, 1208, dtype=torch.long)
        ids[0, 591:593] = torch.tensor([w.VISION_END, w.VISION_START])
        pack = SimpleNamespace(ref_rows=torch.arange(15, 31), query_rows=self.rows,
                               input_ids=ids, pred_row=82)
        module = SimpleNamespace(layer_idx=0, num_key_value_groups=2)
        q, k, v = [x.bfloat16()[None] for x in (self.q, self.k[:2], self.v[:2])]
        stock = lambda *args: (q.transpose(1,2), None)
        table = {w.engine.ATTENTION_NAME: stock}
        with patch.object(w.engine, "_attention", stock), patch.object(w.engine, "ALL_ATTENTION_FUNCTIONS", table):
            for arm in w.OLD + w.NEW:
                with w.intervene(pack, arm, self.maps, [0,1,2,3]) as trace:
                    for i in range(28):
                        module.layer_idx = i
                        out, _ = table[w.engine.ATTENTION_NAME](module, q, k, v, scaling=.2)
                self.assertIs(table[w.engine.ATTENTION_NAME], stock)
                changed = (out != q.transpose(1,2)).flatten(2).any(2)[0].nonzero().flatten().tolist()
                self.assertEqual(changed, [] if arm == w.BASE else self.rows.tolist())
                if arm in w.NEW:
                    maps = check.reconstruct(self.cells, self.pos.tolist())
                    check.verify_trace(arm, trace, maps)
                    trace["layers"][0][w.METRICS.index("mass_error")] = .01
                    with self.assertRaises(AssertionError):
                        check.verify_trace(arm, trace, maps)
            with self.assertRaises(RuntimeError):
                with w.intervene(pack, w.NEW[0], self.maps, []):
                    raise RuntimeError("early stop")
            self.assertIs(table[w.engine.ATTENTION_NAME], stock)

    def test_endpoint_counts(self):
        pairs = {i:{s:{"view_id":str(i)+s} for s in ("normal","visible")} for i in range(180)}
        keys = [k for j in range(8) for k in w.expected(list(pairs)[j::8],pairs)]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(len(keys), 2912)
        self.assertEqual(sum(a in w.OLD for a,_,_ in keys), 32)


if __name__ == "__main__":
    unittest.main()
