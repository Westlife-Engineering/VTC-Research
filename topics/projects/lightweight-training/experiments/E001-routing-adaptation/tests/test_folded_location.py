"""Synthetic checks for block geometry, direction selectivity and matched swaps."""
import unittest

import numpy as np

from lt import folded_location as f


class Folded(unittest.TestCase):
    def test_all_cells_and_boundary(self):
        grid=np.zeros((16,16),int)
        for i,j in np.ndindex(grid.shape):
            grid[i,j]=1
            t=f.target(grid)
            self.assertEqual((t["g"],t["local"]),(f.Q[2*(i//8)+(j//8)],f.Q[2*((i%8)//4)+(j%8)//4]))
            grid[i,j]=0
        grid[7,7],grid[8,8],grid[0,0]=4,3,1
        t=f.target(grid)
        self.assertEqual((t["g"],t["local"],t["blocks"]),(f.Q[0],None,2))
        self.assertEqual(t["local_mass"],[4,0,0,4])
        grid[8,8]=5
        self.assertIsNone(f.target(grid)["g"])
        with self.assertRaises(ValueError):
            f.target(np.zeros_like(grid))

    def test_normalization(self):
        x=np.array([[2.,3.,6.,10.],[1.,1.,1.,1.]])
        s=f.normalized(x,1)
        self.assertTrue(np.isfinite(s).all() and (s[:,1]==0).all() and (s[1]==0).all())
        y=x*4-19
        y[:,1]=99
        np.testing.assert_allclose(f.normalized(y,1),s)

    def test_matched_and_assignment(self):
        items=[]
        for product in ("p","q"):
            for i in (1,2,3,3):
                score=np.zeros((2,4))
                score[1]=[1.,-3.,7.,2.]
                score[1,i]+=2
                items.append(dict.fromkeys(("score","unit","letter","actual","forced","fraction"),score))
                items[-1].update(g=f.Q[0],product=product,local=f.Q[i],camera=i)
        def run(*extra):
            return next(f.paired(items,("product","g",*extra),300,499,12,{}))
        r=run()
        self.assertEqual((r["items"],r["pairs"],r["products"],r["max_reuse"]),(8,10,2,3))
        self.assertEqual((r["before"],r["after"],r["delta"],r["low"],r["high"]),(0.,2.,2.,2.,2.))
        self.assertEqual(run("camera")["pairs"],0)
        for t in items:
            t["score"][1,f.Q.index(t["local"])]-=2
        r=run()
        self.assertEqual((r["delta"],r["p_two"]),(0.,1.))

    def test_global_collapse(self):
        score=np.array([[10.,1.,1.,1.],[-10.,1.,1.,1.]])
        row=dict.fromkeys(("score","unit","letter","actual","forced","fraction"),score)
        obs=f.measures(dict(**row,g=f.Q[0],local=f.Q[1],none=np.zeros(2)))
        self.assertEqual(np.diff(obs["local_global"]).item(),20.)
        self.assertEqual(np.diff(obs["score_others"]).item(),0.)


if __name__=="__main__":
    unittest.main()
