import unittest
import torch
from claimkey.axis import center,extract,fit,geometry,inject,opposite,encode


class Axis(unittest.TestCase):
    def test_fit(self):
        g=torch.Generator().manual_seed(4387)
        u=torch.randn(17,generator=g)
        y=torch.randn(25,4,generator=g)
        x=y[:,:,None]*u+torch.randn(25,1,17,generator=g)
        a,s=fit(x,y)
        d=encode(x,y,a)
        for k in ("cue","pc"):
            self.assertTrue(.999<s[k]["r"]<1.001)
            torch.testing.assert_close(d[k].unsqueeze(-1)*a[k],center(x),rtol=.002,atol=.0003)
            self.assertTrue(s[k]["energy"]>.999)
        self.assertLess(s["random"]["energy"],.5)
    def test_rotation(self):
        n=26
        a=tuple(tuple(torch.randn(2,3,n,6) for j in range(2)) for h in range(4))
        b=tuple(tuple(torch.randn(2,3,n,6) for j in range(2)) for h in range(4))
        u=torch.randn(2,n,3).repeat(1,1,2)
        slots=[dict(ends=v) for v in ([6,10,15,20],[5,9,17,20])]
        geo=geometry(u.cos(),u.sin(),slots)
        t=inject(b,extract(a,b,geo),geo)
        for i,(k,v) in enumerate(t):
            expected=b[i][0][:,:,:-1].clone()
            for j,z in enumerate(slots):
                expected[j,:,z["ends"]]=a[i][0][j,:,z["ends"]]
            torch.testing.assert_close(k,expected)
            torch.testing.assert_close(v,b[i][1][:,:,:-1])
    def test_order(self):
        views=[dict(options=x) for x in [["a","b","c","d"],["b","d","a","c"]]]
        x=torch.tensor([[1.,2,3,4],[22.,44,11,33]])
        y=opposite(x,views)
        self.assertEqual(y.tolist(),[[11,22,33,44],[2,4,1,3]])
        self.assertTrue(torch.equal(opposite(y,views),x))


if __name__=="__main__":
    from scorecard import parents
    from common import save
    t=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(Axis))
    assert t.wasSuccessful() and t.testsRun==3
    save("summary.json",dict(inputs=parents(),passed=t.testsRun))
