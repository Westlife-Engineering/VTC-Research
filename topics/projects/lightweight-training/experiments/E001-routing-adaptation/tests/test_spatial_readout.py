"""CPU-only checks for W1 response extraction and training isolation."""
import unittest

import numpy as np
import torch

from lt import spatial_readout as sr
from lt.routes import Routes


class Readout(unittest.TestCase):
    def test_axes(self):
        # Anti-diagonal and diagonal corners have distinct x/y sign pairs.
        idx = np.asarray([0,1,14,15,16,17,30,31,224,225,238,239,240,241,254,255])
        for q,peak in enumerate((0,15,240,255)):
            d = np.where(idx==peak,.8,.25)
            loc,vis,shape,w = sr._scalar(idx,d,.2,.05)
            for m in ("peak","mass","relative","centroid","excess","pair","neighbor"):
                self.assertEqual(int(loc[m].argmax()),q)
            self.assertEqual(shape.shape,(4,13))
            self.assertAlmostEqual(w.sum(),1.)
            self.assertAlmostEqual(vis["peak"],.525)
            self.assertEqual(vis["roll"],vis["peak"])
            self.assertEqual(np.count_nonzero(w),len(idx))

    def test_missing_and_flat(self):
        idx = np.array([16*y+x for y in range(4) for x in range(4)])
        loc,vis,shape,w = sr._scalar(idx,np.full(16,.25),.25,1e-4)
        self.assertTrue(np.isfinite(shape).all())
        self.assertTrue(np.isfinite(np.stack(list(loc.values()))).all())
        self.assertEqual(float(w[1:].sum()),0.)
        self.assertEqual(vis["relative"],0.)
        with self.assertRaises(ValueError):
            sr._scalar(idx[::-1],np.full(16,.25),.25,1e-4)
        with self.assertRaises(ValueError):
            sr._scalar(idx,np.full(16,np.nan),.25,1e-4)

    def test_grid_mirror(self):
        rng = np.random.default_rng(32)
        idx = np.sort(rng.choice(256,64,replace=False))
        d = rng.uniform(.2,.75,size=len(idx))
        loc,vis,shape,w = sr._scalar(idx,d,.2,.05)
        for flag,axis in ((15,1),(240,2)):
            ids = idx^flag
            order = ids.argsort()
            inv = np.arange(4)^axis
            other,alerts,features,_ = sr._scalar(ids[order],d[order],.2,.05)
            np.testing.assert_allclose(features[inv],shape)
            for m in set(sr.RULES)-{"roll"}:
                np.testing.assert_allclose(loc[m],other[m][inv])
                self.assertAlmostEqual(vis[m],alerts[m])

    def test_pair_assignment(self):
        s = np.array([[0,1,0,0],[1,0,0,0],[0,0,0,0],[0,0,0,0]])
        i,j = np.array([0,2]),np.array([1,3])
        y = np.array([1,0,2,3])
        np.testing.assert_array_equal(sr._assignment(s,y,i,j),[1.,.5])
        np.testing.assert_array_equal(sr._assignment(s+np.arange(4),y,i,j),[1.,.5])
        np.testing.assert_array_equal(sr._assignment(-s,y,i,j),[0.,.5])

    def test_training_rows_only(self):
        rng = np.random.default_rng(42)
        blocks = {key:rng.normal(size=(32,4,w)) for key,w in (("shape",13),("q",118),("z",37),("roll",118))}
        train = np.arange(32)<24
        truth = rng.integers(-1,4,size=32)
        for mode in sr.HEADS:
            coef = sr._fit(blocks,truth,train,mode)
            other = {key:np.where(train[:,None,None],x,x*87) for key,x in blocks.items()}
            changed = sr._fit(other,np.where(train,truth,-1),train,mode)
            np.testing.assert_array_equal(coef,changed)
            scores = sr._apply(blocks,mode,coef)
            rev = sr._apply({key:x[:,::-1] for key,x in blocks.items()},mode,coef)
            np.testing.assert_allclose(scores[:,::-1],rev)

    def test_actual_slot(self):
        rng = torch.Generator().manual_seed(23)
        def image():
            return dict(z=torch.randn(256,3584,generator=rng).bfloat16(),
                        h16=torch.randn(256,4,1280,generator=rng).bfloat16(),hw=(16,16))
        pair = Routes(image(),[image()])
        for k in sr.BUDGETS:
            slot = pair.route("wide",k)
            idx = slot["idx"].clone()
            loc,vis = sr.readout(pair,slot)
            d = np.asarray(pair.wide)
            best = int(d.argmax())
            self.assertEqual(loc.argmax(),2*(best//16>=8)+(best%16>=8))
            self.assertAlmostEqual(vis,np.sort(d)[-2:].mean())
            coeff = np.zeros(1294)
            coeff[0] = 1.
            score,value = sr.readout(pair,slot,"shape_q",(k,"shape_q",coeff))
            np.testing.assert_allclose(score,loc)
            self.assertEqual(value,loc.max())
            self.assertTrue(torch.equal(idx,slot["idx"]))
            with self.assertRaises(ValueError):
                sr.readout(pair,slot,"shape_q",(99,"shape_q",coeff))


if __name__=="__main__":
    unittest.main()
