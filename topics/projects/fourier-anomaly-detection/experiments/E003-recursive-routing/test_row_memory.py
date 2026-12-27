"""Synthetic tests on CPU. No model, library or CUDA required."""
import unittest
import torch
import row_memory as mem
from row_probe import masked_scores,measure
from frontend import patch_scores


class RowMemoryTest(unittest.TestCase):
    def test_identity_counts(self):
        for n in (12,32):
            order=list(range(n))[::-1]
            chosen=mem.whole_ids(order)
            self.assertEqual(chosen,list(range(3*n//4,n)))
            for k in mem.POLICIES:
                local=None if k=="whole" else torch.arange(n*4).reshape(n,4)%4
                ids=mem.indices(n,chosen,k,local,4)
                self.assertEqual(len(ids),4*n)
                self.assertEqual(len(set(ids.tolist())),4*n)
                self.assertIs(mem.leave_out(ids,None,cells=4),ids)
                total=0
                for i in range(n):
                    other=mem.leave_out(ids,i,cells=4)
                    self.assertNotIn(i,(other//16).tolist())
                    total+=len(other)
                    self.assertEqual(len(other)*144,mem.sizes(n,chosen,i)[k])
                self.assertEqual(total,4*n*(n-1))

    def test_data_alignment(self):
        seq=mem.indices(4,[2],"cycle",torch.tensor([[0,1],[3,2],[2,0],[0,3]]),2)
        self.assertEqual(seq.tolist(),[0,5,11,14,18,20,24,31])
        all_ids=mem.indices(4,[2],"whole",cells=2)
        self.assertEqual(all_ids.tolist(),list(range(16,24)))

    def test_reject(self):
        for bad in ([1,1],[3,8],[2,1],[1]):
            with self.assertRaises(AssertionError):
                mem.indices(8,bad,"whole",cells=4)
        with self.assertRaises(AssertionError):
            mem.whole_ids([1]*32)
        with self.assertRaises(AssertionError):
            mem.indices(8,[1,2],"cycle",torch.full((8,1),4),cells=1)
        with self.assertRaises(AssertionError):
            mem.leave_out(torch.arange(8),2,cells=4)

    def test_mask_vs_physical(self):
        g=torch.Generator().manual_seed(12)
        q=torch.randn(16,13,generator=g).bfloat16()
        bank=torch.randn(192,13,generator=g).bfloat16()
        grid=torch.arange(12*4).reshape(12,4)
        for mode in mem.POLICIES:
            k=None if mode=="whole" else grid%4
            ids=mem.indices(12,[0,6,11],mode,k,4)
            for i in (None,0,4,11):
                legal=mem.leave_out(ids,i,cells=4)
                pred=masked_scores(q,bank,legal)
                direct=patch_scores(q,bank.index_select(0,legal),4)[0]
                torch.testing.assert_close(pred,direct,atol=1.e-6,rtol=0)
                if i is not None:
                    altered=bank.clone()
                    altered[i*16:(i+1)*16]=q
                    self.assertTrue(torch.equal(masked_scores(q,altered,legal),pred))

    def test_absolute_loo_whole(self):
        n=12
        raw=torch.rand(n*2304,3,generator=torch.Generator().manual_seed(4)).bfloat16()
        q=raw[2304:4608]
        kept={mode:mem.indices(n,[1,5,9],mode,None if mode=="whole" else torch.zeros(n,576,dtype=torch.long))
              for mode in mem.POLICIES}
        result,checks=measure(q,raw,kept,1,audit=True)
        self.assertEqual(checks["checks"],4)
        self.assertEqual(result.shape,(4,576))
        self.assertTrue(torch.equal(result[1],result[2]))
        self.assertTrue(torch.equal(result[1],result[3]))
        actual=patch_scores(q,raw.view(n,2304,3)[[5,9]].flatten(0,1),576)[0]
        self.assertTrue(torch.equal(actual,result[0]))


if __name__=="__main__":
    unittest.main()
