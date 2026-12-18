import unittest
from itertools import combinations
import numpy as np

import axes as a
import assess as b
import scale_run as r
import geometry
from statistics6 import calibrate, _prepare
from conditional.resample import METRICS, RAW, evaluate


class ScaleTests(unittest.TestCase):
    def test_header(self):
        self.assertEqual(len(a.levels()),578)
        self.assertEqual(len(a.PRIMARY),18)
        self.assertEqual(sum(len(a.AXES[k]) for k in a.PRIMARY),128)
        self.assertEqual(len(a.ALIASES),2356)
        self.assertEqual(len(a.PATHS),2356)
        self.assertEqual(len(a.ARMS),2575)
        self.assertEqual(len(set(a.ARMS)),len(a.ARMS))
        for fields in b.families().values():
            self.assertEqual(len(set(fields)),2356)

    def test_controls(self):
        self.assertEqual(a.AXES['beta_linear'][0.],'ST')
        self.assertEqual(a.AXES['lambda'][0],'V')
        self.assertEqual(a.AXES['lambda'][4],'ST')
        self.assertEqual(a.AXES['beta_fixed'][1],'DY')
        self.assertEqual(a.AXES['D3_quota'][192],'AN')
        self.assertEqual(a.AXES['A3_weight'][1],a.MID)
        self.assertEqual(a.AXES['A1_k'][1],'ST')
        self.assertEqual(a.AXES['C_fixed']['base'],'B1')
        self.assertEqual(a.AXES['C_linear']['base'],'B_progress_linear_max_0p2')
        for basis in ('fixed','linear'):
            for arm in a.AXES['C_'+basis].values():
                v=(a.ext.NEW|a.ext.MATCH)[arm]
                self.assertEqual((v['b'],v['strength'],v['lam']),(basis,a.ext.S[basis],4.))

    def test_all_switches(self):
        gates=np.array([[0,0],[0,1],[1,0],[1,1]])
        ids=a.decisions(gates)
        x=np.random.default_rng(18).random((4,len(a.ext.COMBINED)))
        mat=a.gather(x,ids)
        for j,spec in enumerate(a.SWITCHES.values()):
            for i,v in enumerate(gates):
                endpoint=spec['high_arm' if v[a.GATES.index(spec['gate'])] else 'low_arm']
                k=a.ext.COMBINED.index(endpoint)
                self.assertEqual(ids[i,j],k)
                self.assertEqual(mat[i,len(a.ext.COMBINED)+j],x[i,k])
        with self.assertRaises(ValueError):
            a.decisions(gates+1)

    def test_spread(self):
        x=np.row_stack((np.arange(576),np.ones(576),np.tile([0,1],288)))
        np.testing.assert_array_equal(r.descriptor(x),[287.5,0.,1.])
        np.testing.assert_array_equal(r.descriptor(x+10),r.descriptor(x))

    def test_all_pair_radius(self):
        x=np.random.default_rng(19).normal(size=(78,17))
        errors=[]
        for i,j in combinations(range(x.shape[1]),2):
            delta=x[:,i]-x[:,j]
            errors.append(abs(delta[1:]-delta[0]))
        self.assertAlmostEqual(b.max_range(x),np.quantile(np.max(errors,axis=0),.95),places=12)

    def test_external_products(self):
        x=np.array([[1.,0.,0.],[.1,.7,.2],[0.,.5,.5]])
        n,c,j,i,oracle,proxy=b.local_choices(x,.005)
        np.testing.assert_array_equal(n,[1,2,1])
        np.testing.assert_array_equal(c,[1,2,1])
        np.testing.assert_array_equal(j,[1,0,0])
        self.assertEqual(i,1)
        self.assertAlmostEqual(proxy,1./30)
        self.assertAlmostEqual(oracle,2.2/3)

    def test_bound(self):
        rng=np.random.default_rng(23)
        for _ in range(20):
            d=rng.random(87)
            x=rng.random(87)
            j=(d+4*x).argmax()
            left,right=geometry.switch_interval(d,x,j)
            self.assertLessEqual(left,4.)
            self.assertGreaterEqual(right,4.)
            for w in np.geomspace(.01,300,70):
                self.assertEqual((d+w*x).argmax()==j,left<=w<=right)

    def test_simulated_analysis(self):
        rng=np.random.default_rng(60)
        def sample(n,role):
            q=[]
            for i in range(n):
                k=f'{role}{i}'
                q.append(dict(id=k,group_id=k,category='surface',gold=int(role=='test' and i%4!=1),
                        micro=int(role=='test' and i%4==2)))
            x=rng.normal(size=(n,len(a.ext.COMBINED)))
            ids=a.decisions(rng.integers(0,2,size=(n,2)))
            return _prepare('KSDD2',role,q,a.gather(x,ids),a.ARMS,None)
        c=sample(40,'cal')
        t=sample(52,'test')
        cal=calibrate('KSDD2',c.samples,c.scores,arm_ids=a.ARMS)
        raw,pts=evaluate(c,t,cal.cuts,0,len(a.ARMS),7)
        est=dict(zip(METRICS,raw))
        products=dict(zip(RAW,pts.swapaxes(0,1)))
        cats=list(t.products)
        tables=b.rs.tables('KSDD2',a.ARMS,t.samples,t.scores,cal,est,products,cats)
        outputs=b.sensitivity('KSDD2',est,products,cats)
        flips=b.switches('KSDD2',t.samples,t.scores,est,products,cats,cal,tables['quality'])
        self.assertEqual(len(outputs['ranges']),195*6)
        self.assertEqual(len(outputs['levels']),578*6)
        self.assertEqual(len(outputs['scene']),195*2)
        self.assertEqual(len(flips['switch_transfers']),2356*2*3)
        self.assertTrue(all(not v['heldout_other'] for v in outputs['ranges']))


if __name__=='__main__':
    unittest.main()
