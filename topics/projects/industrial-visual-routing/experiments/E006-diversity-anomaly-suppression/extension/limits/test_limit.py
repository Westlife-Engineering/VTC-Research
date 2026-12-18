import itertools
import unittest
import numpy as np

from limit import best, favorable_auc, frontier, product, reachable


class Ceiling(unittest.TestCase):
    def test_cut_support(self):
        rng=np.random.default_rng(182)
        for n in (2,3,5,20,21,40):
            x=rng.integers(0,10,(n,3))
            if n>6:
                x[6:]=x[6:,0,None]
            rank=(95*n+99)//100-1
            observed={sorted(v)[rank] for v in itertools.product(*(np.unique(r) for r in x))}
            self.assertEqual(set(reachable(x)),observed)

    def test_all_choices_and_ties(self):
        rng=np.random.default_rng(46)
        masks=np.array([0,0,1,1,1],bool)
        tiny=np.array([0,0,0,1,1],bool)
        for _ in range(10):
            cal=rng.integers(-2,4,(3,2))
            x=rng.integers(-2,4,(5,2))
            options,stats=product(cal,x,masks,tiny)
            exact=[]
            auc_values=[]
            for v in itertools.product(*x):
                y=np.array(v)
                auc_values.append(np.mean([float(a>b)+.5*float(a==b) for a in y[masks] for b in y[~masks]]))
                for t in itertools.product(*cal):
                    check=y>max(t)
                    exact.append(((check&~masks).sum(),(check&tiny).sum(),(check&masks).sum()))
            self.assertAlmostEqual(max(auc_values),stats['auc'])
            for goal in ('micro','all'):
                states=frontier([options],goal)
                for cap in range(3):
                    want=[v for v in exact if v[0]<=cap]
                    path=best(states,cap)
                    if not want:
                        self.assertIsNone(path)
                    else:
                        key=lambda z:(z[1],z[2],-z[0]) if goal=='micro' else (z[2],z[1],-z[0])
                        v=path[0]
                        self.assertEqual((v.false,v.tiny,v.positive),max(want,key=key))

    def test_coupled_cap(self):
        rng=np.random.default_rng(709)
        options=[]
        for i in range(5):
            y=np.array([False,False,False,True,True,True])
            tiny=y&(np.arange(len(y))%2==0)
            options.append(product(rng.random((28,3)),rng.random((6,3)),y,tiny)[0])
        for goal in ('micro','all'):
            states=frontier(options,goal)
            for cap in range(9):
                feasible=[]
                def order(p):
                    a=sum(t.tiny for t in p)
                    b=sum(t.positive for t in p)
                    f=sum(t.false for t in p)
                    return (a,b,-f) if goal=='micro' else (b,a,-f)
                for plan in itertools.product(*options):
                    if sum(t.false for t in plan)<=cap:
                        feasible.append(order(plan))
                path=best(states,cap)
                self.assertEqual(order(path) if path else None,max(feasible) if feasible else None)


if __name__=='__main__':
    unittest.main()
