"""Numerical invariants for duplicate key/value and movement decompositions."""
import unittest
import numpy as np
import torch
from keynumeric.archive import decomp
from keynumeric.paths import indices,bias,layouts,ref,S,N,L,H,LEFT,RIGHT,LOG4,REST,ROUND
from reexpand.cross_times import keys
from reexpand.key_weight import Mode,weights
from reexpand.streamline import contract


class NumericChecks(unittest.TestCase):
    def test_repeated_means_and_saved_residuals(self):
        gen=torch.Generator().manual_seed(7203)
        a=torch.randn(1,3137,384,generator=gen).half()
        idx,seq=indices("cpu")
        self.assertEqual(idx.numel(),RIGHT)
        self.assertEqual(torch.unique(idx).numel(),LEFT)
        self.assertTrue(torch.equal(seq.sort().values,torch.arange(RIGHT)))
        count=idx.bincount()
        self.assertEqual(count[0].item(),1)
        self.assertTrue(torch.equal(torch.where(count==4)[0],torch.arange(S,S+N)))
        for width in (L,H):
            z,saved=contract(a,784,width)
            z+=torch.randn(z.shape,generator=gen).half()
            short=keys(z,saved,width,"L")
            copies=keys(z,saved,width,"R")
            self.assertTrue(torch.equal(short.index_select(1,idx),copies))
            self.assertFalse(torch.equal(copies,keys(z,saved,width,"H")))
            if width==H:
                means=z[:,S:S+4*N].view(1,N,4,-1).float().mean(2).half()
                self.assertTrue(torch.equal(short[:,S:S+N],means))
            else:
                self.assertTrue(torch.equal(short,z))

    def test_true_duplicate_identity(self):
        gen=torch.Generator().manual_seed(7204)
        q,k,v=[torch.randn((1,2,n,64),generator=gen,dtype=torch.double) for n in (7,LEFT,LEFT)]
        idx,seq=indices("cpu")
        vals={m:ref(*layouts(q,k,v,m,idx,seq)) for m in ("raw","order","quad","clean","next","exact","pad")}
        for m in ("order","quad","clean"):
            torch.testing.assert_close(vals[m],vals["raw"],atol=1.e-13,rtol=0.)
        # Padding changes the CPU reduction width. The two paths agree in real arithmetic.
        torch.testing.assert_close(vals["exact"],vals["pad"],atol=1.e-13,rtol=0.)
        self.assertLess(abs(ROUND-REST-LOG4),4.e-9)
        self.assertLess((vals["exact"]-vals["raw"]).abs().max(),1.e-8)
        self.assertGreater((vals["next"]-vals["raw"]).abs().max(),1.e-6)

    def test_log_prior(self):
        for q in (L,H):
            for phase in (0,1):
                kind,shift=weights(Mode(q,"next",phase))[phase]
                self.assertEqual(kind,"L")
                src=bias("next","cpu",torch.half)
                np.testing.assert_array_equal(src.flatten().numpy(),shift.astype(np.float16))
                kind,shift=weights(Mode(q,"fine",phase))[phase]
                self.assertEqual(kind,"H")
                self.assertAlmostEqual(np.exp(shift).sum(),LEFT)
                self.assertEqual(np.count_nonzero(shift),4*N)

    def test_flip_symmetry(self):
        rng=np.random.default_rng(7205)
        n=17
        a,b=[(rng.integers(0,35,size=16+n+56).astype(float),rng.integers(0,2,size=(n,2,2))) for _ in range(2)]
        left=decomp(a,b,n)
        right=decomp(b,a,n)
        np.testing.assert_allclose(left[:,:3],-right[:,:3],atol=1.e-12)
        np.testing.assert_allclose(left[:,3:],right[:,[4,3,6,5]],atol=1.e-12)
        np.testing.assert_allclose(decomp(a,a,n),0,atol=1.e-12)
        for j in range(2):
            mixed=(a[0],b[1]) if j==0 else (b[0],a[1])
            delta=decomp(a,mixed,n)
            np.testing.assert_allclose(delta[:,1:3] if j==0 else delta[:,0],0,atol=1.e-12)


if __name__=="__main__":
    unittest.main()
