import unittest
from itertools import product
import numpy as np
from binary_limit import thresholds, measure, maximize


class TestPairs(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(42)
        self.m=5

    def test_every_pair(self):
        for n in (1,11,20,21,55,294):
            x=self.rng.integers(-3,6,(n,self.m)).astype(float)
            t=self.rng.integers(-3,6,(41,self.m)).astype(float)
            y=np.arange(len(t))%3==0
            micro=y&(np.arange(len(t))%2==0)
            for fraction in (0,.05,.65,1):
                g=self.rng.random(n)<fraction
                h=self.rng.random(len(t))<fraction
                out=measure(x,t,g,h,y,micro)
                cut=thresholds(x,g)
                for a,b in product(range(self.m),repeat=2):
                    ref=np.where(g,x[:,b],x[:,a])
                    v=np.where(h,t[:,b],t[:,a])
                    u=sorted(ref)[(95*n+99)//100-1]
                    self.assertEqual(u,cut[a,b])
                    self.assertEqual(out['micro'][a,b],((v>u)&micro).sum())
                    self.assertEqual(out['tp'][a,b],((v>u)&y).sum())
                    self.assertEqual(out['fp'][a,b],((v>u)&~y).sum())
                    diff=v[y,None]-v[~y][None]
                    self.assertAlmostEqual(out['auroc'][a,b],((diff>0)+.5*(diff==0)).mean())

    def test_budget(self):
        choices=list(product(range(3),repeat=2))
        s=[{k:self.rng.integers(0,12,(3,3)) for k in ('fp','tp','micro')} for _ in range(3)]
        for personal in (False,True):
            for goal in ('micro','all'):
                k1,k2=('micro','tp') if goal=='micro' else ('tp','micro')
                def evaluate(q):
                    def count(key):
                        return sum(v[key][p] for v,p in zip(s,q))
                    return count(k1),count(k2),-count('fp')
                feasible=product(choices,repeat=3) if personal else [[c]*3 for c in choices]
                table=[evaluate(q) for q in feasible]
                for budget in (0,5,11,17,30):
                    want=max((r for r in table if r[2]>=-budget),default=None)
                    route=maximize(s,budget,goal,personal)
                    self.assertEqual(evaluate(route) if route else None,want)


if __name__=='__main__':
    unittest.main()
