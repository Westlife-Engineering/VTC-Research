"""Independent tests for cross-layer fusion, reference scaling and tail routing."""
import inspect
import sys
import unittest
import numpy as np

from common6 import ALL, digest, hashfile, require
import risk as s
from routing import route as p2, SIGNALS as p2_signals, ACTIVE as p2_paths


def example(n=12,m=8):
    g=np.random.default_rng(826)
    return (g.uniform(size=(m,4,576)).astype('f4'),g.uniform(size=(n,4,576)).astype('f4'),
            g.normal(size=(n,20)),np.argsort(g.random((m,20,576)),axis=2)[:,:,:192])


class Tests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(s.DIRECT),326)
        self.assertEqual(len(set(s.ARM_IDS)),1875)
        self.assertEqual(len(s.ACTIVE),495)
        self.assertEqual(list(inspect.signature(s.route).parameters),['query','normal','measurements'])

    def test_sort(self):
        x,b,t,o=example()
        both=np.concatenate((b,x)).astype('f8')
        f=s.signals(x,b)
        for name,v in s.DIRECT.items():
            if v['mode']!='raw':
                continue
            ix=s.BANDS[v['layers']]
            surf=sum(both[-1,i] for i in ix)/len(ix)
            ref=sum(sorted(surf)[-v['k']:])/v['k']-v['background']*sum(surf)/len(surf)
            self.assertAlmostEqual(ref,f[name][-1],12)

    def test_norm(self):
        x,b,t,o=example()
        f=s.signals(x,b)
        both=np.concatenate((b,x)).astype('f8')
        z=[]
        for i in (2,3):
            v=np.array([sum(sorted(h)[-12:])/12-sum(h)/576 for h in both[:,i]])
            a=np.median(v[:len(b)])
            d=np.median(abs(v[:len(b)]-a))
            z.append((v-a)/d)
        np.testing.assert_allclose(f['post_16.24_12_1'],(z[0]+z[1])*.5,rtol=0,atol=1.e-10)
        np.testing.assert_allclose(f['post_three_6_0'],s.previous.features(x,b)[0]['mean6'],rtol=0,atol=0)

    def test_shuffling(self):
        x,b,t,o=example()
        h,d,z=s.route(x,b,t)
        for result,ref in zip(s.route(x[[5,2,1]],b,t),(h,d,z)):
            np.testing.assert_array_equal(result,ref[[5,2,1]])
        a=s.gather(np.ones((len(x),64)),h,d,z)
        self.assertTrue((a[:,64:64+len(s.ACTIVE)]==1.).all())
        left=a[:,s.ARM_IDS.index(s.ONLY[0]):s.ARM_IDS.index(s.REMOVED[0])]
        right=a[:,s.ARM_IDS.index(s.REMOVED[0]):]
        np.testing.assert_allclose(left+right,2.)

    def test_equivalent_decisions(self):
        for n in (12,32):
            x,b,t,o=example(n)
            h,d,_=s.route(x,b,t)
            prior,raw=p2(x,b,o,t)
            for k in ('align1','support6'):
                for i in s.QUANT:
                    np.testing.assert_array_equal(prior[:,list(p2_paths).index(f'S_{k}_{i}_nearest')],
                                                  h[:,s.PATHS.index(f'Q{i}_{k}_avg')])
                np.testing.assert_array_equal(d[:,list(s.DIRECT).index(k)],raw[:,p2_signals.index(k)])

    def test_analytic_path(self):
        x,b,t,o=example()
        f=s.signals(x,b)
        a,_=s.choose(f,t)
        k='raw_three_6_1'
        y=f[k]
        mu=np.median(y[:len(b)])
        scale=1.4826*np.median(abs(y[:len(b)]-mu))
        for p,q in s.PROFILE.items():
            g=t.mean(0)+q*t.std(0)
            for i,value in enumerate(y[len(b):]):
                target=min(g)+(max(g)-min(g))*max(0,min(1,.5+((value-mu)/scale-1.5)/2))
                j=min(range(20),key=lambda h:abs(g[h]-target))
                self.assertEqual(s.COLUMNS[j],a[i,s.PATHS.index(f'Z3_{k}_{p}')])

    def test_degenerate_statistics(self):
        x,b,t,o=example()
        b.fill(1.)
        x.fill(1.)
        t.fill(1.)
        h,d,z=s.route(x,b,t)
        self.assertTrue(np.isfinite(d).all())
        self.assertTrue((h==s.COLUMNS[0]).all())
        self.assertTrue((z==0).all())


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2,stream=sys.stdout).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    require(result.wasSuccessful() and result.testsRun==7,'severity functional tests')
    print('verified',hashfile(s.DIR/'risk.py'),digest(s.inventory()))
