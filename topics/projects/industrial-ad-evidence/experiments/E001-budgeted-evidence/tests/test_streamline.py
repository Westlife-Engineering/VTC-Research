"""Artificial checks for ranking chronology and preservation of per-cell residuals."""
import unittest
import torch
from reexpand.streamline import designs,switch,Decrease,run_segments
from reexpand.quarter_score import contrasts


class Progression(unittest.TestCase):
    def test_decreasing(self):
        for bad in ((196,)*7,(196,)*7+(197,),(0,)*8,(123.,)*8,(784,)*8):
            with self.assertRaises(ValueError):
                Decrease(bad)
        a,b=switch(294,98),switch(196,196)
        self.assertEqual(a.depth_cost,b.depth_cost)
        self.assertGreater(a.attention_cost,b.attention_cost)
        self.assertEqual(len(dict(contrasts())),29)

    def test_identity_and_counts(self):
        x=torch.randn((1,3137,384),generator=torch.Generator().manual_seed(5701)).half()
        for cfg in sum(designs().values(),()):
            observed=[]
            def blocks(z,a,b):
                observed.extend([z.shape[1]]*(b-a))
                return z
            torch.testing.assert_close(run_segments(x,cfg,blocks),x,rtol=0,atol=0)
            self.assertEqual(observed,[785+3*k for k in cfg.ks])

    def test_carried_residuals(self):
        # Linear updates with small exactly representable values make one final
        # expansion algebraically identical to repeated expansion and contraction.
        x=torch.arange(3137.).remainder(14)[None,:,None].expand(1,-1,384).contiguous()
        def block(z,a,b):
            return z*.5+float(a+b)
        for k in ((392,)*4+(98,)*4,(594,392,245,245,98,98,48,24)):
            keep=run_segments(x,Decrease(k),block)
            reset=run_segments(x,Decrease(k,True),block)
            torch.testing.assert_close(keep,reset,rtol=0,atol=0)


if __name__=="__main__":
    unittest.main()
