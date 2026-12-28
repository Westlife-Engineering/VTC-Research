"""No-label spatial priors. Reversible controls must keep each value and the same sum."""
import unittest
from types import SimpleNamespace
import torch

from lt.mass import focus_weights, intervention, mask


class FocusChecks(unittest.TestCase):
    def test_permutation_and_sum(self):
        torch.manual_seed(43)
        for k in [16,64]:
            d=torch.rand(256)
            idx=d.topk(k).indices.sort().values
            a,b,c=(focus_weights(d,idx,u+'1') for u in ['focus','roll','reverse'])
            for z in (a,b,c):
                self.assertAlmostEqual(z.mean().item(),1.,places=5)
                self.assertTrue(torch.equal(z.sort().values,a.sort().values))
            self.assertTrue(torch.equal(b,a.roll(k//2)))
            self.assertEqual(int(c.argmax()),int(d[idx].argmin()))
            self.assertEqual(int(a.argmax()),int(d[idx].argmax()))
            constant=focus_weights(torch.ones_like(d),idx,'focus1')
            self.assertTrue(torch.equal(constant,torch.ones_like(a)))

    def test_tail_only(self):
        d=torch.linspace(0,1,256)
        idx=torch.arange(240,256)
        query=dict(idx=idx,z=torch.zeros(16,2),meta=dict(name='wide'))
        specs=[intervention(SimpleNamespace(wide=d.tolist()),[{},query],u)
               for u in ('focus1','focus4','zero')]
        self.assertTrue(torch.allclose(specs[1][0].exp(),4*specs[0][0].exp()))
        batch=[(torch.zeros(56,3),torch.zeros(3,56),[4,7],[(1,17),(20,36)])]
        m,z=mask(batch,specs[1]),mask(batch,specs[2])
        self.assertTrue(torch.equal(m[:,:,:36],z[:,:,:36]))
        self.assertTrue(torch.equal(m[:,:,:,:20],z[:,:,:,:20]))
        self.assertTrue(torch.equal(m[:,:,:,36:],z[:,:,:,36:]))
        self.assertTrue(torch.equal(m[0,0,-1,20:36],specs[1][0]))

    def test_broken_keys(self):
        for idx in [[1,1],[0,3],[-1,1]]:
            with self.assertRaises(AssertionError):
                focus_weights(torch.ones(3),torch.tensor(idx),'focus1')
