"""CPU synthetic tests only. Includes nuisance drift and no-target-leakage checks."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import context_probe as cp, context_transfer as ct


class ContextProbe(unittest.TestCase):
    def test_grid_and_readout(self):
        g,l=cp.GRID["G"],cp.GRID["L"]
        a=cp.coords(g,g)
        b=cp.coords(l,g)
        self.assertEqual(a["G_quad"].mean(),1.)
        self.assertEqual(b["G_quad"].mean(),.25)
        self.assertTrue((a["whole_mse"]==0).all())
        np.testing.assert_allclose(a["prefer_G"],-b["prefer_G"])
        self.assertTrue((b["prefer_G"]<0).all())

    def test_dose_and_attraction(self):
        t=torch.tensor([[1.,0.],[0.,2.]])
        w=t.flip(0)
        align=torch.full((2,),90.)
        a=cp.distance(w,cp.vectors(t),cp.vectors(w),cp.vectors(t)[0],align)
        np.testing.assert_allclose(a["norm_error"],[1.,.5])
        for k in ("degrees_whole","angle_mismatch","relative_error"):
            np.testing.assert_allclose(a[k],0)
        np.testing.assert_allclose(a["move_cos"],1)
        np.testing.assert_allclose(a["advantage"],1)
        with self.assertRaises(ValueError):
            cp.vectors(t*0)

    def test_aligned_perfect_normal_predicts_reference(self):
        rng=torch.Generator().manual_seed(181)
        rw,rt=[torch.randn(256,128,generator=rng).bfloat16() for _ in range(2)]
        a=ct.edit(rt,rw,rt,"aligned")
        v,n=cp.vectors(a)
        u,nt=cp.vectors(rt)
        w,_=cp.vectors(rw)
        self.assertLess(float((1-(v*w).sum(-1)).abs().max()),1e-5)
        self.assertLess(float((n/nt-1).abs().max()),.005)
        self.assertGreater(float((1-(u*w).sum(-1)).mean()),.8)

    def test_oracle_changes_only_measurements(self):
        rng=torch.Generator().manual_seed(832)
        tile,rw,rt=[torch.randn(256,3584,generator=rng).bfloat16() for _ in range(3)]
        fake=dict(weight=np.zeros((3584,2)),bias=np.zeros(2))
        r=dict(group_id="piece",view_id="image",category="p",visibility="normal",support_view_ids=["ref"])
        with patch.object(cp,"load_head",return_value=fake):
            x,y=[cp.run_case(r,0,list(range(64)),tile,rw,rt,w,ct.edit) for w in (rw,rt)]
        for a,b in zip(x,y,strict=True):
            if a["mode"]!="whole":
                self.assertEqual(a["signature"],b["signature"])
            if a["mode"] in cp.MODES[1:]:
                self.assertLess(a["max_angle_mismatch"],.05)
                self.assertLess(a["max_norm_error"],.005)
        self.assertNotEqual(x[0]["cos_whole"],y[0]["cos_whole"])

    def test_cluster_pairing(self):
        rows=[]
        for i in range(384):
            for scope in ("TW64","grid256"):
                for mode in (*cp.MODES,"whole"):
                    rows.append(dict(scope=scope,mode=mode,group=i,product=str(i%24),panel=str(i//192),
                                     state="visible",signature="x",value=i+int(mode=="aligned")))
        result,products=cp.tables(rows,100,23)
        self.assertEqual(len(products),24*2*9)
        for r in result:
            expected=int(r["b"]=="aligned")
            np.testing.assert_allclose([r[k] for k in ("low","high","delta")],expected)
        rows[1]["group"]=999
        with self.assertRaises(ValueError):
            cp.tables(rows,100,23)


if __name__=="__main__":
    unittest.main()
