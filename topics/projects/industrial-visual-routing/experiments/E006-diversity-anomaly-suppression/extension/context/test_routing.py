"""Audit spatial utility by enumeration, test replay identities and label-free invariance."""
from collections import Counter
import inspect
import sys
import unittest

import numpy as np

from common6 import ALL, digest, hashfile, require
from evidence import above, features, local, normal_properties, utility
import routing as r
import policy


def synthetic(n=12,m=9):
    gen=np.random.default_rng(384)
    x=gen.uniform(size=(m,4,576)).astype('f4')
    b=gen.uniform(size=(n,4,576)).astype('f4')
    u=np.argsort(gen.random((m,len(r.FORMULA),576)),axis=2)[:,:,:192].astype('i2')
    z=gen.normal(size=(n,len(policy.ARMS)))
    return x,b,u,z,z[:,[policy.ARMS.index(a) for a in r.FORMULA]].copy()


def points(q):
    row,col=divmod(int(q),24)
    return {i*24+j for i in range(max(0,row-1),min(24,row+2))
            for j in range(max(0,col-1),min(24,col+2))}


class Tests(unittest.TestCase):
    def test_layout(self):
        self.assertEqual(len(set(r.ARM_IDS)),2261)
        self.assertEqual(Counter(x['group'] for x in r.PROBES.values()),
            dict(location=288,context=6,hard=168,soft=72,band=144,matched=48))
        self.assertEqual(len(r.NEGATIVES),10)
        self.assertEqual(list(inspect.signature(r.route).parameters),['query','refs','orders','normal'])
        self.assertNotIn('FULL',r.FORMULA)

    def test_geometry(self):
        x,b,u,_,_=synthetic()
        z=np.arange(576)*-.25-1
        for i in range(576):
            v=z[sorted(points(i))]
            self.assertAlmostEqual(local(z)[i],.5*(max(v)+sum(v)/len(v)))
        x[0,2,[0,23,552,575]]=2.
        field=x[:,2]
        for s in (True,False):
            out=utility(u,field,k=6,shift=s)
            for i,d in enumerate(field):
                ids=sorted(range(576),key=lambda j:-d[j])[:6]
                if s:
                    ids=[((j//24+12)%24)*24+((j%24+12)%24) for j in ids]
                for j,w in enumerate(u[i]):
                    keep=set(w)
                    f=np.array([int(h in keep) for h in ids])
                    g=np.array([len((points(h)-{h}) & keep)/(len(points(h))-1) for h in ids])
                    grid=len({(p//48,p%24//2) for p in w})/144
                    for a,ref in zip(('core','ring','outside','grid'),(f.mean(),(f*g).mean(),g.mean(),grid)):
                        self.assertAlmostEqual(out[a][i,j],ref)

    def test_cdf_and_transport(self):
        v=np.array([1,4,1,2,1,1.1,2,3,4,5])
        np.testing.assert_array_equal(above(v,4),[0,2,2,3,3,4])
        np.testing.assert_array_equal(r.ramp(np.array([0.,.75,.875,.9375,1.]),28),[0.,0.,.5,.75,1.])
        *_,n=synthetic()
        ave,w=normal_properties(n,r.ANCHOR)
        for j in range(len(ave)):
            self.assertAlmostEqual(w[j],sum(abs(a-b) for a,b in zip(
                sorted(n[:,j]),sorted(n[:,r.ANCHOR])))/len(n))

    def test_sentinel_duplicates_and_permutation(self):
        x,b,u,z,normal=synthetic(n=32)
        a,f=r.route(x,b,u,normal)
        aa,ff=r.route(x[::-1],b,u[::-1],normal)
        np.testing.assert_array_equal(a,aa[::-1])
        np.testing.assert_array_equal(f,ff[::-1])
        sub,small=r.route(x[2:4],b,u[2:4],normal)
        np.testing.assert_array_equal(sub,a[2:4])
        np.testing.assert_array_equal(small,f[2:4])
        x[:,0]=999
        np.testing.assert_array_equal(r.route(x,b,u,normal)[0],a)
        u[0,0,1]=u[0,0,0]
        with self.assertRaises(Exception):
            r.route(x,b,u,normal)

    def test_prior_replay(self):
        for n in (12,32):
            x,b,u,z,normal=synthetic(n=n)
            a,f=r.route(x,b,u,normal)
            p,raw,_,_=policy.dispatch(x,b,z.mean(0),['abc']*len(x))
            for b in (24,28,32):
                for k,lo,hi in (('extremes','ref_low','ref_high'),('AP_D1','AP192','D1_neighbors_10'),
                                ('SETS_D1','SETS_VLM','D1_neighbors_10'),('AP_high','AP192','ref_high')):
                    expected='SW_'+lo+'_to_'+hi+'__16x6_q'+str(b*1000//32)
                    np.testing.assert_array_equal(a[:,r.ACTIVE.index(f'H_16x6_{b}_{k}')],
                                                  p[:,list(policy.ROUTES).index(expected)])
            for k in set(r.SIGNALS)&raw.keys():
                np.testing.assert_array_equal(f[:,r.SIGNALS.index(k)],raw[k])

    def test_replay(self):
        x,b,u,z,normal=synthetic()
        a,f=r.route(x,b,u,normal)
        delta=r.control_scores(a,normal)
        old=np.random.default_rng(123).normal(size=(len(a),len(ALL)))
        scores=r.materialize(old,a,f,delta)
        for i in range(len(a)):
            for j,name in enumerate(r.ACTIVE):
                self.assertEqual(scores[i,len(ALL)+j],old[i,a[i,j]])
        ii=np.array([r.ARM_IDS.index(s) for s in r.ONLY])
        jj=np.array([r.ARM_IDS.index(s) for s in r.REMOVED])
        np.testing.assert_allclose(scores[:,ii]+scores[:,jj]-old[:,[ALL.index('AP192')]],
                                   np.take_along_axis(old,a,1),atol=1.e-12,rtol=0)

    def test_constant_and_first_tie(self):
        x,b,u,_,normal=synthetic()
        b.fill(1.)
        x.fill(1.)
        normal[:]=0
        u[:]=u[:,:1]
        a,f=r.route(x,b,u,normal)
        self.assertTrue(np.isfinite(f).all())
        self.assertTrue((a[:,r.ACTIVE.index('G_align_6_ring_5')]==r.COLS[0]).all())
        self.assertTrue((a[:,r.ACTIVE.index('M_support6_28_5_ring')]==r.COLS[r.ANCHOR]).all())


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2,stream=sys.stdout).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    require(result.wasSuccessful() and result.testsRun==7,'routing tests')
    print('verified',hashfile(r.DIR/'evidence.py'),hashfile(r.DIR/'routing.py'),digest(r.inventory()))
