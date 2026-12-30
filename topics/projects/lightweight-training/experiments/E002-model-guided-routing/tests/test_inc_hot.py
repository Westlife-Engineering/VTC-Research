import unittest
from unittest.mock import patch

import numpy as np
import torch

from e002 import inc_hot as h


class HotTest(unittest.TestCase):
    def test_order(self):
        orders=[h.order("query","R1",i,h.WIDTH) for i in range(3)]
        self.assertEqual(len(h.WIDTH),10)
        self.assertTrue(all(sorted(a)==sorted(h.INPUT) for a in orders))
        self.assertEqual(orders[0],orders[1][::-1])
        self.assertNotEqual(orders[0],orders[2])

    def test_boundary(self):
        f={"boundary":{"guard":.25,"fixed28":.5},"g16":.9}
        self.assertGreater(h.threshold("g16",f),.9)
        self.assertEqual(h.threshold("g16",f),np.nextafter(.9,np.inf))
        self.assertEqual(h.threshold("fixed28",f),.5)
        self.assertEqual(h.threshold("guard",f),.25)
        self.assertEqual(h.threshold("all28",f),-np.inf)

    def test_inputs(self):
        torch.manual_seed(42)
        z=torch.randn(576,16).bfloat16()
        ref={"z":torch.randn_like(z)}
        layers={k:{"dev":torch.randn(576)} for k in (16,24)}
        x={"dev":{h.TAPS.index(k):t["dev"] for k,t in layers.items()},"z":z}
        for name in h.INPUT:
            actual=h.build(name,layers,z,ref)
            expected=h.inc_context.route(h.INPUT[name],x,ref["z"],None)
            for a,b in zip(actual[:4],expected[:4],strict=True):
                self.assertTrue(torch.equal(a,b),name)

    def test_skips(self):
        host=type("Host",(),{"device":"cpu"})()
        with patch.object(h.live,"query",return_value=(None,{},{"g16":{"score":.3}})), \
                patch.object(h,"answer") as decode:
            r,v,locations=h.serve(host,[],{},{"boundary":{"fixed28":.4}},"fixed28",{})
            self.assertFalse(r["alarm"])
            self.assertEqual(r["depth"],16)
            self.assertIsNone(v)
            self.assertEqual(locations,{})
            decode.assert_not_called()


class QuantilesTest(unittest.TestCase):
    def test_repeated_category_unequal_size(self):
        from e002.inc_hot_check import intervals
        response=np.asarray([5,4,6,1,3,2,7,8])
        ids=np.asarray([0,1,1,2,2,3,1,0])
        weights=np.array([[1,1,1,1],[4,0,0,0],[0,0,1,3],[1,0,2,1]],dtype=int)
        means,p95=intervals(response,ids,weights)
        for j,counts in enumerate(weights):
            data=np.repeat(response,counts[ids])
            self.assertAlmostEqual(means[j],data.mean())
            self.assertAlmostEqual(p95[j],np.quantile(data,.95))

    def test_precise_alert_and_skip(self):
        from e002.inc_hot_check import certify
        view="q"
        expected=dict(depth=16,g=.6,alarm=False,binary=None,type=None,positions={},row_hashes=[],quadrant=None)
        data=dict(arm="fixed28",response=expected)
        flags={("R1","abc","fixed28"):dict(fp="0",N_blocks="16",N_type="0",N_binary="0",N_visual="0",n_type_wrong="0")}
        signals={("R1","abc",k):{"n":"0.6","n_loc":"upper-right"} for k in h.ORDER}
        valid=certify(data,{},flags,signals,"N","R1",view,"abc")
        self.assertEqual(valid["early"],1)
        expected["alarm"]=True
        with self.assertRaises(AssertionError):
            certify(data,{},flags,signals,"N","R1",view,"abc")
