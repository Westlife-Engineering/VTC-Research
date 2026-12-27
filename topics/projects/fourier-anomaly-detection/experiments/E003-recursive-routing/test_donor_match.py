"""Check support exclusions and map interchange independently of measured evidence."""
import unittest
import numpy as np
import donor_match as g


class Geometry(unittest.TestCase):
    def test_unmatched(self):
        x=np.zeros((8,3,576,4),dtype=np.float32)
        for i in range(4):
            x[:,0,0,i]=1
            x[i,0,0,i]=0
        d=g.company(x,8)
        self.assertEqual(d["joint"][0,0],1)
        self.assertEqual(d["shuffled"][0,0],0)
        self.assertEqual(d["independent"][0,0],0)
        self.assertEqual(d["probability"][0,0],1)
        self.assertEqual(d["common"][0,0],0)

    def test_support(self):
        n=12
        rnd=np.random.default_rng(41)
        order=rnd.permutation(n).tolist()
        layers=rnd.random((3,n,n,2304),dtype=np.float32)
        layers[:,np.arange(n),np.arange(n)]=np.inf
        raw=np.empty((n,4,576),dtype=np.float32)
        raw[:,0]=.5
        raw[:,1:]=layers.min(axis=2).reshape(3,n,576,4).max(axis=-1).transpose(1,0,2)
        y=g.support(raw,layers,order)
        self.assertEqual(set(y),set(g.ARMS))
        for q in range(n):
            for a,(size,m) in g.SPECS.items():
                donors=[t for t in (order if size=="full" else order[:8]) if t!=q]
                for cell in (0,400,575):
                    z=layers[0,q,donors,cell*4:cell*4+4]
                    common=min(max(row) for row in z)
                    pseudo=min(max(z[(j+p)%len(z),p] for p in range(4)) for j in range(len(z)))
                    target={"independent":max(min(row) for row in z.T),"joint":common,"shuffled":pseudo}[m]
                    self.assertEqual(y[a][q,1,cell],target)
        layers[0,3,3,2]=0
        with self.assertRaises(AssertionError):
            g.support(raw,layers,order)

    def test_evidence(self):
        r=np.random.default_rng(42)
        for n in (12,32):
            order=r.permutation(n).tolist()
            sim=r.uniform(-1.01,1.01,(n,576*13)).astype(np.float32)
            main,modes,v=g.online(sim,order)
            self.assertTrue(all(np.array_equal(x[0],main[0]) for x in modes.values()))
            self.assertTrue(np.array_equal(v["full"]["independent"],main[1:]))
            wrong=order.copy()
            wrong[1]=wrong[0]
            with self.assertRaises(AssertionError):
                g.online(sim,wrong)
            stats=g.defaultdict(g.Counter)
            g.doses(stats,("toy",),np.array([1,2]),v)
            self.assertEqual(len(stats),6)
            self.assertEqual(sum(k["cells"] for k in stats.values()),3*578)

    def test_monotone_donors(self):
        x=np.zeros((8,3,576,4),dtype=np.float32)
        x[-1,1]=np.inf
        with self.assertRaises(ValueError):g.company(x)
        with self.assertRaises(AssertionError):g.company(x[:6])
