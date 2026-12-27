"""D73a numerical checks. Use fixed fixtures, no data dependencies."""
import unittest
import numpy as np
from contrast.score import P
from headscale.commonfit import features,headpos,labels,train
from headscale.extract import MAIN
from headscale.fit import controls,plan
from headscale.score import contrasts
from mapfusion.subpixel import SUB
from subpatch.online import DELTA


class HeadScale(unittest.TestCase):
    def test_centroid_edges(self):
        for n in (20,48,56):
            xy=1024*np.array([[0.,0.],[3.,3.],[n-.5,n-.5]])/n
            ix=np.array([[0,n+1],[0,3*n+3],[n*n-1,n*n-3]])
            near,tag=labels(xy,ix,n)
            np.testing.assert_array_equal(near,[True,True,False,True,True,False])
            np.testing.assert_allclose(tag,[[-.5,-.5],[-.5,-.5],[.5,.5],[-.5,-.5],[0,0],[0,.5]])
            u,v=np.divmod(headpos(ix,n,10*tag),n*SUB)
            np.testing.assert_array_equal((u//SUB)*n+v//SUB,ix)

    def test_vh(self):
        rng=np.random.default_rng(73)
        s=np.arange(20,dtype=float)
        ix=np.zeros((20,2),int)
        v=rng.standard_normal((20,2,9)).astype(np.float32)
        t=rng.standard_normal((20,2,384)).astype(np.float16)
        x=features((s,ix,v,t))
        self.assertEqual(x.shape,(40,406))
        np.testing.assert_array_equal(x[:,:384],t.reshape(40,384))
        y=v.reshape(40,9).astype(float)
        d=np.maximum(y-np.median(y,axis=1,keepdims=True),0)
        np.testing.assert_allclose(controls(x)["median"],d@DELTA/d.sum(1,keepdims=True))
        np.testing.assert_allclose(x,features((10*s+1,ix,10*v.astype(float)+1,t)),atol=1.e-12)

    def test_isolation(self):
        rng=np.random.default_rng(733)
        data={p:{"N672":dict(x=rng.standard_normal((20,406)),base=np.arange(20),
                             near=np.ones(20,bool),tag=rng.standard_normal((20,2)))} for p in P}
        before=train(data,P[0],"N672","H",fold=1)
        self.assertEqual(before[2],50)
        for p in P:
            block=data[p]["N672"]
            modified=np.arange(20)%2==1 if p!=P[0] else np.ones(20,bool)
            block["x"][modified]=np.nan
            block["tag"][modified]=np.nan
        after=train(data,P[0],"N672","H",fold=1)
        for i in (0,1):
            np.testing.assert_array_equal(before[i],after[i])

    def test_registry(self):
        keys=list(contrasts())
        self.assertEqual(len(keys),len(set(keys)))
        all_names={k+"."+name for k in MAIN for name in ["zero","median",*dict(plan())]}
        self.assertEqual(len(all_names),60)
        for _,left,right in keys:
            self.assertTrue(left in all_names and right in all_names and left!=right)


if __name__=="__main__":
    import os
    from common import save
    result=unittest.main(exit=False).result
    assert result.wasSuccessful()
    if "IED_OUT" in os.environ:
        save("summary.json",dict(tests=result.testsRun,ok=True))
