"""CPU checks of intermediate grid order, distances and normal statistics."""
import unittest
import numpy as np
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
from features6 import (fit_pca, inverse_window, local_stats, loo_distances, normalize, patch_scores,
                       pca_scores, stable_neighbors)


class TestFeatures(unittest.TestCase):
    def test_inverse(self):
        class Position:
            get_window_index = Qwen2_5_VisionTransformerPretrainedModel.get_window_index
            window_size, spatial_merge_size, spatial_merge_unit, patch_size = 112, 2, 4, 14
        inv = inverse_window(Position(),torch.tensor([[1,48,48]]))
        self.assertEqual(inv[[0,3,4,23,24,95,96,575]].tolist(), [0,3,16,83,4,95,96,575])
        with self.assertRaisesRegex(ValueError,'direct'):
            inverse_window(Position(),torch.tensor([[1,48,46]]))

    def test_global_nn(self):
        # Exact ties at the block boundary. Include a final chunk shorter than k.
        x = torch.eye(4)
        bank = x.repeat(9,1)
        a0, ds, pos = stable_neighbors(x, bank, k=20, block=7)
        self.assertTrue(torch.equal(a0,torch.zeros_like(a0)))
        for i in range(4):
            ids = sorted(range(36), key=lambda j: (j%4 != i,j))[:20]
            self.assertEqual(pos[i].tolist(), ids)
            self.assertEqual(ds[i].tolist(), [0.]*9+[1.]*11)

    def test_leave_image_out(self):
        # The same source has duplicates in other positions. Removing the diagonal fails.
        bank = torch.eye(3).repeat_interleave(4, dim=0)
        self.assertTrue(torch.equal(loo_distances(bank,rows=4,block=5),torch.ones(3,4)))
        bank[8]=bank[0]
        self.assertEqual(loo_distances(bank,rows=4,block=3)[0].tolist(),[0.]*4)

    def test_local(self):
        values = torch.arange(2*25).float().view(2,25)
        image = values.numpy().reshape(2,5,5)
        for n in (1,3,5):
            stats = local_stats(values,n,shape=5)
            for idx in (0,4,10,12,18,24):
                y,x=divmod(idx,5)
                radius = n//2
                a=image[:,max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]
                np.testing.assert_allclose(stats[:,idx].numpy(), [a.mean(),a.std()], rtol=1e-6)

    def test_patch_and_reference(self):
        bank = torch.tensor([[1.,0.]]).repeat(2304,1)
        q = torch.tensor([[1.,0.],[-1.,0.],[0.,1.],[1.,0.], [0.,1.],[0.,1.],[0.,1.],[0.,1.]])
        bank = torch.cat((bank, torch.tensor([[0.,1.]])))
        value, ref = patch_scores(q,bank,True,2304)
        self.assertEqual(value.tolist(),[1.,0.])
        self.assertEqual(ref.tolist(),[1.,0.])

    def test_pca(self):
        g = torch.Generator().manual_seed(42)
        bank=normalize(torch.randn(127,12,generator=g))
        mu, basis, vals, err=fit_pca(bank, 10)
        other=fit_pca(bank,10)
        self.assertTrue(torch.equal(basis,other[1]))
        x=normalize(torch.randn(34,12,generator=g))
        ranks=(2,5,10)
        actual=pca_scores(x,mu,basis,ranks)
        _,_,v=np.linalg.svd((bank-mu).numpy().astype(float),full_matrices=False)
        query=(x-mu).numpy()
        for rank in ranks:
            target=np.linalg.norm(query-query@v[:rank].T@v[:rank],axis=1)
            np.testing.assert_allclose(actual[rank].numpy(),target,atol=5e-6)
        self.assertLess(err,1.e-5)
        self.assertTrue(torch.all(vals[1:]<=vals[:-1]))


if __name__=='__main__':
    unittest.main()
