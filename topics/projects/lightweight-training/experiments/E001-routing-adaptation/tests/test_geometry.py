"""Verify added geometry can be reversed without altering the retained visual content."""
import unittest

import torch
from lt.evidence import AFFINE, Comparison, add_evidence
from lt.host import Adapter, make_slots
from lt.map_rank import pca
from lt.routes import Routes


class Geometry(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(52)
        def visual():
            return dict(z=torch.randn(256,3584).bfloat16(), hw=(16,16))
        self.routes=Routes(visual(), [visual()])
        self.routes.wide=torch.rand(256).tolist()

    def test_spatial(self):
        slot=make_slots(self.routes,'wide',16,[16])[-1]
        old=slot['z'].clone()
        prior=add_evidence(self.routes,slot,'map')['extra']
        features=add_evidence(self.routes,slot,'xy')['extra']
        mirrored=add_evidence(self.routes,slot,'xy','mirror_x')['extra']
        self.assertTrue(torch.equal(features[:,:8],prior))
        self.assertTrue(torch.equal(mirrored[:,:8],prior))
        self.assertTrue(torch.equal(features[:,[8,10,12,14]], -mirrored[:,[8,10,12,14]]))
        self.assertTrue(torch.equal(features[:,[9,11,13,15]], mirrored[:,[9,11,13,15]]))
        self.assertTrue(torch.equal(old,slot['z']))
        self.assertTrue(torch.equal(add_evidence(self.routes,slot,'affine')['extra'],prior[:,1:2]))

    def test_merge_scalar(self):
        r=self.routes
        for k in [16,36,64]:
            for name in ['merge_mix','merge_single','merge_mean','merge_avg','reserve_peak']:
                slot=r.route(name,k)
                initial=torch.tensor(slot['meta']['selected_wide'])
                data=add_evidence(r,slot,'map')['extra']
                self.assertTrue(torch.equal(data[:,0],initial))
                self.assertEqual(len(slot['idx']),k)
                self.assertEqual(sorted(sum(slot['sources'],[])),list(range(256)))
                with self.assertRaises(AssertionError):
                    add_evidence(r,slot,'h16')

    def test_grad(self):
        for f in (*AFFINE,'xy','xy_only','xy_common','xy_null','rank_xy'):
            m=Comparison(Adapter('m512'),f)
            slot=add_evidence(self.routes,self.routes.route('merge_mix',16),f)
            z=slot['z']
            new=m(z,slot['extra'])
            self.assertTrue(torch.equal(z,new))
            new.float().square().mean().backward()
            self.assertTrue(m.up.weight.grad.norm()>0)
            self.assertTrue(all(v.grad is None for v in m.base.parameters()))
            if f=='affine':
                self.assertEqual(sum(v.numel() for v in m.parameters() if v.requires_grad),7168)

    def test_rank(self):
        h=torch.randn(4,5,3)
        p=torch.randn(12,3)
        out,basis=pca(h,p)
        raw=h.double() @ p.double().T
        self.assertAlmostEqual(raw.square().sum(-1).mean().item(),out['mean_norm2'],places=7)
        diff=raw-raw.mean(1,keepdim=True)
        vals=torch.linalg.svdvals(diff.reshape(-1,12)).square()
        self.assertAlmostEqual((vals[0]/vals.sum()).item(),out['spatial']['explained'][0],places=6)
        self.assertAlmostEqual(basis['spatial'][:,0].norm().item(),1.,places=5)


if __name__=='__main__':
    unittest.main()
