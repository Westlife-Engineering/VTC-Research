import unittest

import numpy as np
import torch

from lt import coordinate_cue_audit as a


def case():
    q,arm = {},{}
    for f,options in dict(vis=["Yes","No"],loc=[*a.Q,a.NONE],type=["AK","QS",a.NONE],
                          binding=["AK@upper-left",a.NONE]).items():
        letters = "ABCDE"[:len(options)]
        q[f] = dict(answer="A",question_id=f,option_ids=dict(zip(letters,options)),target=0,letters=letters)
        arm[f] = dict(pred="A",option_order=options,logits=[2.]+[1.]*(len(options)-1))
    return dict(visibility="visible",questions=q,mask_pixels=1024),arm


class CoordinateCueAudit(unittest.TestCase):
    def test_direction_and_lost_diagonal(self):
        s = a.direction([3,2,0,2])
        self.assertEqual((s["direct"],s["axis"]),(a.Q[0],a.Q[1]))
        p = torch.tensor(s["preference"])
        np.testing.assert_allclose(a.cue.offset(p,"cpu"),s["offset"],atol=1e-12,rtol=0)
        self.assertIsNone(a.direction([2,0,0,2])["axis"])
        self.assertIsNone(a.direction([3]*4)["direct"])

    def test_reconstruction_and_tamper(self):
        rng = torch.Generator().manual_seed(2812)
        s = a.direction([3,2,0,2])
        for k in (16,64):
            idx = torch.arange(0,256,256//k)
            z = torch.randn((k,3584),generator=rng).bfloat16()
            dose = {}
            for name in a.MODES:
                out,info = a.cue.edit(z,idx,s["preference"],name)
                info.update(scores=s["scores"],preference=s["preference"])
                record = info,a.k1.rs.signature(out)
                m,_ = a.verify(z,idx,s,name,record)
                dose[name] = m[:,6]
            for x,y in a.PAIRS[:5]:
                np.testing.assert_allclose(dose[x],dose[y],rtol=0,atol=1e-9)
            with self.assertRaises(ValueError):
                a.verify(z,idx,s,"grid",(info,"wrong"))
            info["measurements"][0][0] += .001
            with self.assertRaises(ValueError):
                a.verify(z,idx,s,"grid",record)
            with self.assertRaises(ValueError):
                a.verify(z,idx,a.direction([2,0,1,0]),"grid",record)

    def test_no_direction(self):
        z = torch.randn(16,3584,generator=torch.Generator().manual_seed(17)).bfloat16()
        idx = torch.arange(16)
        for m in a.MODES:
            out,v = a.expected(z,idx,[0.,0.],m)
            self.assertTrue(torch.equal(out,z))
            np.testing.assert_allclose(v[:,6:],0,atol=1e-12)

    def test_actual_forced_wrong_and_tie(self):
        r,p = case()
        s = a.direction([3,2,0,2])
        self.assertTrue({"direct_right","axis_wrong","disagree","tiny"}<=set(a.strata(r,s)))
        p["loc"].update(pred="E",logits=[1.,2.,1.,1.,3.])
        scores = a.response(r,p,s)
        self.assertTrue(scores["axis_strict"])
        self.assertFalse(scores["axis_follow"])
        self.assertEqual(scores["axis_vs_truth"],1)
        p["loc"].update(pred="B",logits=[2.,2.,1.,1.,1.])
        scores = a.response(r,p,s)
        self.assertTrue(scores["axis_follow"])
        self.assertFalse(scores["axis_strict"])
        self.assertTrue(scores["loc_concrete"])
        self.assertFalse(scores["loc_strict"])
        self.assertEqual(scores["loc_fractional"],.5)
        self.assertFalse(scores["singles"])

    def test_product_pairing(self):
        def score(products):
            x = np.array([[[0,1]],[[0,1]],[[1,0]]],float)
            return next(a.estimates({},["hit"],("a","b"),[("a","b")],products,x,200,77))
        r = score(["a","a","b"])
        self.assertEqual((r["lo"],r["hi"],r["up"],r["down"]),(-1,1,2,1))
        self.assertAlmostEqual(r["delta"],1/3)
        self.assertEqual(score(["a"]*3)["reps"],0)


if __name__=="__main__":
    unittest.main()
