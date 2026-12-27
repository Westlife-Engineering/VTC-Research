import unittest
from collections import Counter

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from kernels.packed import attention,plan,segmented,dense_masks


class WindowTests(unittest.TestCase):
    def test_edges(self):
        for side,expected in [(392,{64:9,32:6,16:1}),(672,{64:36}),(1008,{64:81}),
                              (420,{64:9,48:6,36:1}),(364,{64:9,16:6,4:1})]:
            spec=plan(side)
            self.assertEqual(Counter(spec.lengths),expected)
            self.assertEqual(sum(spec.lengths),(side//14)**2)
        with self.assertRaises(ValueError):
            plan(393)

    def test_vs_dense(self):
        torch.manual_seed(42)
        for side in (56,112,140,168,196,224,392):
            spec=plan(side)
            n=sum(spec.lengths)
            q,k,v=torch.randn(n,3,2,8).unbind(1)
            group=torch.repeat_interleave(torch.arange(len(spec.lengths)),torch.tensor(spec.lengths))
            for local in (False,True):
                mask=group[:,None].eq(group) if local else torch.ones(n,n,dtype=torch.bool)
                self.assertTrue(torch.equal(mask,dense_masks(side,"cpu")[int(not local)][0]))
                dense=sdpa(*(t.transpose(0,1)[None] for t in (q,k,v)),mask[None]).squeeze(0).transpose(0,1)
                if local:
                    torch.testing.assert_close(attention(q,k,v,segmented(side,"cpu")),dense,rtol=1e-5,atol=1e-6)
                torch.testing.assert_close(attention(q,k,v,spec if local else None),dense,rtol=1e-5,atol=1e-6)


if __name__=="__main__":
    unittest.main()
