import unittest

import numpy as np

from lt import exchange_fit as ef


class ExchangeFit(unittest.TestCase):
    def sample(self,n=96):
        rng=np.random.default_rng(101)
        x=rng.normal(size=(n,8,len(ef.FEATURES)))
        x[...,0]=1
        x[...,1]=np.arange(n)[:,None]/n
        x[...,-4:]=np.eye(4)[np.arange(8)//2]
        y=x[...,2]-x[...,3]-.25
        return x,y,np.arange(n)%24

    def test_no_leak(self):
        x,y,prod=self.sample()
        folds,scores,models=ef.oof(x,y,prod)
        self.assertEqual(set(folds),set(range(6)))
        self.assertTrue(all(len(set(folds[prod==j]))==1 for j in set(prod)))
        altered=y.copy()
        altered[folds==1]+=np.arange(8)*100
        _,s2,_=ef.oof(x,altered,prod)
        for label,a in scores.items():
            np.testing.assert_array_equal(a[folds==1],s2[label][folds==1])
        self.assertGreater(ef.correlation(scores["full"],y)["within"],.99)
        self.assertLess(ef.correlation(scores["random_labels"],y)["within"],.5)
        for key in ("full","within","rank"):
            self.assertEqual(ef.scores(x[0],models[key]).shape,(8,))

    def test_option_and_tie(self):
        p=np.full((3,8),-1.)
        p[1,4]=0
        p[2,[2,3]]=1
        np.testing.assert_array_equal(ef.decision(p,stop=True),[0,0,3])
        np.testing.assert_array_equal(ef.decision(p,stop=False),[1,5,3])
        np.testing.assert_array_equal(ef.gain(np.array([[.1,.3,.4]])),[[.3-.1,.4-.1]])

    def test_ci(self):
        v=[np.nan,1,2,3,0,-1]
        out=ef.mean_ci(v,ef.resample([0,1,1,2,2,2],200,42))
        self.assertEqual((out["up"],out["down"],out["n"],out["mean"]),(3,1,5,1.))
        self.assertTrue(out["lo"]<=1<=out["hi"])

    def test_all_axes(self):
        x,y,prod=self.sample()
        rows=[dict(category=str(p),visibility="visible" if j%2 else "normal") for j,p in enumerate(prod)]
        values=dict(features=np.stack((x,x)))
        shape=(2,2,len(x),9,2,3)
        ce=np.full(shape,10.)
        ce[:,:,:,1:,:,:]-=y[None,None,:,:,None,None]
        specific=ce.copy()
        specific[:,:,::2]=np.nan
        specific[...,0]=np.nan
        values.update(ce=ce,hits=ce<10,alarm=ce>10,specific_ce=specific,specific_hits=specific*.01)
        effect,association,detail,weights=ef.analyze(values,rows,100)
        self.assertEqual(len(weights),4)
        self.assertEqual(set(effect[0]),set(effect[-1]))
        self.assertTrue(all(r["within"]>.99 for r in association if r["source"]=="order_corr"))
        self.assertEqual(detail["fold"].shape,(len(x),))
        for arm in weights:
            e={r["policy"]:r for r in effect if r["target"]==arm and
               r["metric"]=="utility" and r["base"]=="parent"}
            self.assertGreater(e["full"]["mean"],e["random_labels"]["mean"])
            self.assertGreaterEqual(e["upper"]["mean"],e["full_stop"]["mean"])

    def test_reject(self):
        x,y,prod=self.sample()
        with self.assertRaises(ValueError):
            ef.models(x,y,-y)
        with self.assertRaises(ValueError):
            ef.fold_ids(prod%4)
        with self.assertRaises(ValueError):
            ef.linear(x,np.zeros((len(x),7)))
        x[0,0,0]=np.nan
        with self.assertRaises(ValueError):
            ef.linear(x,y)

