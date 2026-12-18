"""Inventory, stable anomaly mass and end-to-end CPU witnesses for P19."""
from collections import Counter
from itertools import product
import json
import unittest
import numpy as np
from extension.spatial_coverage import wc_routes as w


class Selectors(unittest.TestCase):
    def test_design(self):
        meta=w.inventory()
        self.assertEqual(json.loads(json.dumps(meta,allow_nan=False)),meta)
        self.assertEqual(Counter(k['group'] for k in meta['arms']),
                         dict(spatial=6,demand=6,grid=40,no_space=2,**{'lambda':6}))
        self.assertEqual(len(w.ARMS),60)
        self.assertEqual(set(w.CELLS),{(d,a,l,*state) for d,a,l,state in
            product(w.D,w.A,w.WEIGHT,w.SUPPRESSION)})
        specs={tuple(x[k] for k in ('v','k','anomaly','lam','beta','local')) for x in meta['arms']}
        self.assertEqual(len(specs),60)
        for row in meta['arms']:
            self.assertTrue(row['beta']!=0 or not row['local'])
            self.assertTrue(row['lam']!=0 or row['beta']==0)

    def test_features(self):
        ap=np.arange(576,dtype=np.float32)/576
        signal=np.arange(576,dtype=np.float64)//4
        a,d,v,u,fall=w.features(ap,signal)
        self.assertFalse(fall)
        self.assertEqual(v[:6].tolist(),[572,573,574,575,568,569])
        self.assertEqual(u[:6].tolist(),[575,574,573,572,571,570])
        np.testing.assert_array_equal(a['signal'][v],ap[u])
        for k,weights in d.items():
            self.assertEqual(float(weights.sum()),576.)
            if k:
                self.assertEqual(set(np.flatnonzero(weights>.5)),set(v[:k]))
                self.assertEqual(weights.max(),.5+288/k)
                self.assertEqual(weights.min(),.5)
        a,d,v,u,fall=w.features(ap,signal*0)
        self.assertTrue(fall)
        np.testing.assert_array_equal(a['ap'],a['signal'])
        np.testing.assert_array_equal(u,v)
        for key in (np.nan,-1.,np.inf):
            ap[0]=key
            with self.assertRaises(ValueError):
                w.features(ap,signal)

    def test_diagonal(self):
        raw=np.eye(576,dtype=np.float32)
        ap=np.arange(576,dtype=np.float32)*.001
        signal=np.arange(576,dtype=np.float64)%7
        orders,stats=w.choose(raw,ap,signal)
        self.assertEqual(tuple(orders),w.ARMS)
        self.assertEqual(tuple(stats),w.ARMS)
        self.assertEqual(json.loads(json.dumps(stats,allow_nan=False)),stats)
        a,d,v,u,_=w.features(ap,signal)
        for item in w.DESIGN:
            arm=item['arm']
            values=d[item['k']]+item['lam']*a[item['anomaly']]
            expect=np.argsort(-values,kind='stable')[:192]
            np.testing.assert_array_equal(orders[arm],expect)
            self.assertEqual(stats[arm]['zero_steps'],0)
            self.assertEqual(stats[arm]['positive_C'],0)
            self.assertAlmostEqual(stats[arm]['coverage'],1/3)
            self.assertEqual(stats[arm]['ap_selected'],len(set(expect)&set(u[:192])))

    def test_dense_witness(self):
        rng=np.random.default_rng(84)
        x=rng.normal(size=(576,29))
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        raw=(x@x.T).astype(np.float32)
        ap=rng.uniform(0,.6,576).astype(np.float32)
        signal=rng.normal(size=576)
        orders,stats=w.choose(raw,ap,signal)
        a,d,v,u,_=w.features(ap,signal)
        geometry=w.cover.prepare(raw)
        for spec in (w.DESIGN[5],w.DESIGN[6],w.DESIGN[31],w.DESIGN[45],w.DESIGN[-1]):
            arm=spec['arm']
            order,info=geometry.kernel(float(spec['v'])).select(d[spec['k']],a[spec['anomaly']],
                lam=spec['lam'],beta=spec['beta'],local=spec['local'],dense=True)
            np.testing.assert_array_equal(order,orders[arm])
            self.assertEqual(stats[arm]['weighted'][-1],float(info['weighted_coverage'][-1]/576))
            self.assertAlmostEqual(info['score'].sum(),stats[arm]['gain_sum']+stats[arm]['anomaly_contribution'])
            self.assertGreaterEqual(stats[arm]['penalty'],0.)


if __name__=='__main__':
    unittest.main()
