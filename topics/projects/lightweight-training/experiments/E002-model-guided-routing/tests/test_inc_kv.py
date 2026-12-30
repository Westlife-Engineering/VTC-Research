import unittest

import torch

from e002.inc_kv import SCHEDULES, LAYERS, choose, suffix_sdpa, Tracker


class SelectiveCacheTests(unittest.TestCase):
    def test_schedules(self):
        self.assertEqual(len(SCHEDULES),13)
        for i in range(1,5):
            a,b=[set(SCHEDULES[x+str(i)]) for x in ("w","now")]
            self.assertEqual(a|b,set(LAYERS))
            self.assertFalse(a&b)
            self.assertEqual(len(a),7)
        self.assertEqual(len(SCHEDULES["every4"]),7)

    def test_cache_lengths(self):
        data=tuple((torch.arange(591).view(1,1,591,1)+i,torch.zeros(1,1,591,1)) for i in LAYERS)
        idx=torch.arange(576).reshape(24,24)[::3,::3].flatten()
        bank=choose(dict(data=data),idx,SCHEDULES["w2"])
        c=Tracker(bank)
        self.assertTrue(torch.equal(bank[2][0].flatten()[15:],idx+18))
        self.assertEqual(bank[7][0].size(2),591)
        for n in (65,1,1):
            for i in range(28):
                x=torch.zeros(1,1,n,1)
                k,v=c.update(x,x,i)
        self.assertEqual(len(c.calls),84)
        self.assertEqual(c.calls[-1][-1],79+67)
        self.assertEqual(c.calls[-21][-1],591+67)
        self.assertEqual(bank[-1][0].size(2),79)
        with self.assertRaises(AssertionError):
            choose(dict(data=data),idx.roll(1),())

    def test_offset(self):
        rng=torch.Generator().manual_seed(123)
        q,k,v=[torch.randn(1,h,n,8,generator=rng) for h,n in ((4,9),(2,19),(2,19))]
        scale=.35
        got=suffix_sdpa(q,k,v,2,scale)
        mask=torch.arange(19)[None,:]>10+torch.arange(9)[:,None]
        attn=(q@k.repeat_interleave(2,1).transpose(2,3)*scale).masked_fill(mask,-torch.inf).softmax(-1)
        gold=(attn@v.repeat_interleave(2,1)).transpose(1,2)
        torch.testing.assert_close(got,gold)
        v[:,:,-1,:]+=1e3
        got2=suffix_sdpa(q,k,v,2,scale)
        torch.testing.assert_close(got2[:,:-1],got[:,:-1])
        self.assertFalse(torch.equal(got2[:,-1],got[:,-1]))
