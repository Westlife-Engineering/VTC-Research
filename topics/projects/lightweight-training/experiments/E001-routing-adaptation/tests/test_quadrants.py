import unittest

import torch
from torch.nn import functional as F

from lt.evidence import Comparison
from lt.host import Adapter, WIDTH
from lt.learn import inputs
from lt.quadrants import FEATURES, select
from lt.regions_compact import region_vectors
from lt.routes import Routes


def sample():
    return dict(z=torch.randn(256, WIDTH).bfloat16(), h16=torch.randn(256,4,1280).bfloat16(), hw=(16,16))


class TestFourRegions(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(330)
        self.p = Routes(sample(),[sample()])

    def make(self, feature, k=16):
        return inputs(self.p, 'quad', k, dict(feature=feature, ref_k=[16]))[-1]

    def test_promotions(self):
        self.p.wide = [1.]*256
        order, data = select(self.p,4)
        self.assertEqual(order, [0,8,128,136])
        self.assertEqual(data['promoted'],3)
        slot = self.p.route('quad',16)
        self.assertEqual(slot['idx'].tolist(), list(range(14))+[128,136])
        self.assertEqual(slot['meta']['promoted'],2)
        self.assertTrue(torch.equal(self.p.z[slot['idx']], slot['z']))
        with self.assertRaises(ValueError):
            select(self.p,3)

    def test_source(self):
        f, cells, kids = region_vectors(self.p)
        common = self.make('map')
        mask = torch.searchsorted(common['idx'],cells)
        extra = {}
        for feature in FEATURES:
            slot = self.make(feature)
            self.assertEqual(common['sources'],slot['sources'])
            self.assertEqual(cells.tolist(),slot['meta']['peaks'])
            self.assertEqual(kids.tolist(),slot['meta']['children'])
            self.assertTrue(torch.equal(common['extra'],slot['extra'][:,:8]))
            self.assertEqual(torch.nonzero(slot['extra'][:,8]).flatten().tolist(),mask.sort().values.tolist())
            extra[feature]=slot['extra'][mask,9:]
        torch.testing.assert_close(F.normalize(extra['v_peak'],dim=-1), f[:,1:])
        torch.testing.assert_close(extra['v_peak'].roll(2,0),extra['v_rolled'])
        torch.testing.assert_close(F.normalize(extra['v_merger'],dim=-1),F.normalize(self.p.z[cells].float(),dim=-1))
        for key in ('v_center','v_delta','v_ref'):
            self.assertFalse(torch.equal(extra['v_peak'],extra[key]))
        self.assertTrue(torch.isfinite(extra['v_ref']).all())

    def test_initialization_and_gradient(self):
        torch.manual_seed(81)
        a = Comparison(Adapter('m512'),'map')
        torch.manual_seed(81)
        b = Comparison(Adapter('m512'),'v_peak')
        self.assertTrue(all(torch.equal(b.state_dict()[k],v) for k,v in a.state_dict().items()))
        z = self.make('v_peak')
        pred = b(z['z'], z['extra'])
        self.assertTrue(torch.equal(a(z['z'],z['extra'][:,:8]),pred))
        pred.float().square().mean().backward()
        self.assertIsNone(b.base.up.weight.grad)
        self.assertGreater(b.up.weight.grad.norm(),0)
        self.assertGreater(b.content_up.weight.grad.norm(),0)
        with torch.no_grad():
            b.content_up.weight.normal_(std=0.1)
            x=b(z['z'],z['extra'])
            self.assertTrue(torch.equal((x!=pred).any(1),z['extra'][:,8].bool()))

    def test_fixed_projection(self):
        for key in ('v_peak','v_delta'):
            src=self.make(key)
            idx=torch.searchsorted(src['idx'],torch.tensor(src['meta']['peaks']))
            base=dict(feature=key,action='eval',ref_k=[16])
            for policy in ('off','flip_x','flip_y','uniform'):
                spec=dict(base,content_control=policy)
                slot=inputs(self.p,'quad',16,spec)[-1]
                self.assertEqual(slot['sources'],src['sources'])
                self.assertTrue(torch.equal(slot['z'],src['z']))
                x,y=slot['extra'],src['extra']
                self.assertTrue(torch.equal(x[:,:8],y[:,:8]))
                self.assertTrue(torch.equal(x[y[:,8]==0],y[y[:,8]==0]))
                if policy=='off':
                    self.assertFalse(x[:,8].any())
                    self.assertTrue(torch.equal(x[:,9:],y[:,9:]))
                elif policy=='uniform':
                    torch.testing.assert_close(x[idx,9:],y[idx,9:].mean(0).expand(4,-1))
                else:
                    z=torch.tensor([1,0,3,2] if policy=='flip_x' else [2,3,0,1])
                    self.assertTrue(torch.equal(x[idx,9:],y[idx[z],9:]))
                with self.assertRaises(ValueError):
                    inputs(self.p,'quad',16,dict(spec,action='train'))
                with self.assertRaises(ValueError):
                    inputs(self.p,'quad',16,dict(spec,feature='map'))

    def test_limits(self):
        with self.assertRaises(ValueError):
            inputs(self.p,'wide',16,dict(feature='v_peak',ref_k=[16]))
        with self.assertRaises(ValueError):
            Routes(self.p.q, list(self.p.refs)*2).route('quad',16)
        with self.assertRaises(AssertionError):
            inputs(self.p,'quad',16,dict(feature='v_peak',control='shift',ref_k=[16]))
