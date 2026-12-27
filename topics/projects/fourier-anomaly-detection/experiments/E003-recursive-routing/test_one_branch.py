"""Synthetic checks for the D113 stopping protocol."""
import unittest
from unittest.mock import Mock
import numpy as np
import one_branch as ob


class Branch(unittest.TestCase):
    def test_cut_matches_expansion(self):
        gen=np.random.default_rng(0)
        for _ in range(12):
            cal=gen.integers(0,7,size=25)
            cx=gen.integers(0,9,size=25)
            w=gen.integers(0,5,size=(7,25))
            input_x=gen.integers(-1,13,size=12)
            y=gen.integers(-1,15,size=12)
            for g in (0.,4.,8.,12.):
                for low in (False,True):
                    for high in (False,True):
                        pars=ob.fit(cx,cal,g,low,high,w)
                        alarms,stage=ob.replay(input_x,y,g,low,pars)
                        for k,(side,t,top) in enumerate(zip(*pars,strict=True)):
                            x0=np.repeat(cx,w[k])
                            y0=np.repeat(cal,w[k])
                            self.assertEqual(top,max(x0) if high else np.inf)
                            def pair(u,v):
                                if high and u>top:
                                    return 2,u
                                if low and u<g:
                                    return 0,u
                                return 1,v
                            keys=sorted(map(pair,x0,y0))
                            cut=keys[len(keys)-len(keys)//20-1]
                            self.assertEqual((side,t),cut)
                            for j,(u,v) in enumerate(zip(input_x,y,strict=True)):
                                q=pair(u,v)
                                self.assertEqual(alarms[k,j],q>cut)
                                self.assertEqual(stage[k,j]==1,side==q[0]==1)
                                calls=[]
                                hit,route,key=ob.call(u,g,low,high,side,t,top,
                                                      lambda:calls.append(j) or v)
                                self.assertEqual(calls,[j] if stage[k,j]==1 else [])
                                self.assertEqual((hit,route),(alarms[k,j],stage[k,j]))
                                self.assertEqual(hit,key>cut)

    def test_boundaries(self):
        x=np.r_[np.zeros(16),3.,4.,4.,4.]
        y=np.r_[np.arange(16),8.,8.,7.,9.]
        side,t,h=ob.fit(x,y,3.,True,True,np.ones((1,20),int))
        self.assertEqual((side[0],t[0],h[0]),(1,8.,4.))
        q=np.array([0,3,4,5])
        input_y=np.array([np.nan,8.,9.,np.nan])
        hit,stage=ob.replay(q,input_y,3.,True,(side,t,h))
        self.assertEqual(stage.tolist(),[[0,1,1,2]])
        self.assertEqual(hit.tolist(),[[False,False,True,True]])
        with self.assertRaises(ValueError):
            ob.replay(q,input_y*float("nan"),3.,True,(side,t,h))

    def test_one_product(self):
        n=54
        rows=[dict(group_id=str(i),dataset="VisA",product="demo",role="A" if i<14 else "calibration",
                   label=int(6<=i<14),tiny=10<=i<14) for i in range(n)]
        gen=np.random.default_rng(1)
        fields={a:gen.integers(0,10,size=n).astype(float) for a in ob.SINGLE}
        g=6.
        fields[ob.R]=np.where(fields[ob.X]>=g,fields[ob.U],fields[ob.am.LF])
        seeds=[np.random.default_rng(s) for s in (13,14)]
        total,point,out=ob.product("VisA","demo",rows,np.arange(14),np.arange(14,n),fields,g,
                                    np.arange(n)<7,seeds)
        self.assertEqual(set(point),set(ob.ARMS))
        self.assertTrue(all(r["calls"]==r["n"]<=r["population"] for r in out["uplift"]))
        ob.pool(out)
        self.assertTrue(all(r["only_blind"]==0 for r in out["extremes"]))

    def test_unavailable_late(self):
        call=Mock(side_effect=RuntimeError)
        for u in (0.,3.,5.,9.):
            hit,route,key=ob.call(u,10.,True,True,0,4.,5.,call)
            self.assertEqual(hit,u>4.)
            self.assertIn(route,(0,2))
        call.assert_not_called()
        self.assertEqual(ob.call(2.,1.,False,True,1,3.,1.,call)[1],2)

    def test_upper_blind_is_nested(self):
        # An extreme normally flagged image may relax the conditioned boundary.
        a=np.arange(20)
        w=np.ones((2,20),int)
        w[1,-1]=0
        t,_,r=ob.ex.bounds(a,a,w)
        side,k,m=ob.fit(a,a,0.,False,True,w)
        self.assertTrue(np.array_equal(k,t))
        self.assertEqual((m-r).tolist(),[1.,0.])
        with self.assertRaises(ValueError):
            ob.fit(a,a,0.,True,True,np.zeros_like(w))


if __name__=="__main__":
    unittest.main()
