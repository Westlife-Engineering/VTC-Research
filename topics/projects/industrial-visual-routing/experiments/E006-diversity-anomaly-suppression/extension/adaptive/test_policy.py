"""Independent checks of routing, not post-selected LM output, with full split topology."""
from collections import Counter
import hashlib
import itertools
import sys
import unittest

import numpy as np

from common6 import ALL, cohort, digest, hashfile, require
from normal_support import HERE_A
from policy import (ARMS, DIAGNOSTICS, FORMULA, GATE, LEVEL, PRIMARY, ROUTES, ALL_IDS,
                    changed, dispatch, inventory, materialize, risks)


def fixture(n=32):
    rng=np.random.default_rng(42)
    return (rng.uniform(size=(17,4,576)).astype('f4'), rng.uniform(size=(n,4,576)).astype('f4'),
            rng.uniform(size=len(ARMS)), [hashlib.sha256(str(i).encode()).hexdigest() for i in range(17)],
            rng.normal(size=(17,len(ALL))))


class GateTests(unittest.TestCase):
    def test_grid(self):
        rows=inventory()
        grid=[(r['lower'],r['higher']) for r in rows if r['role']=='grid']
        self.assertEqual(grid,list(itertools.permutations(FORMULA,2)))
        self.assertEqual(len(FORMULA),20)
        self.assertEqual(len(set(ALL_IDS)),628)
        self.assertEqual((len(ROUTES),len(DIAGNOSTICS)),(537,27))
        self.assertEqual(len(PRIMARY),5)
        self.assertEqual(changed('ST','D1_neighbors_10'),'D')
        self.assertEqual(changed('ST','V'),'lambda')
        self.assertEqual(changed('ST','B1'),'beta')
        self.assertEqual(changed('ST','A2_block_16'),'A')
        self.assertEqual(changed('AP192','D1_neighbors_10'),'D+A')

    def test_rank_boundaries_and_extreme_normal_means(self):
        for n in (12,32):
            x,b,m,h,sc=fixture(n)
            b[:]=np.arange(n)[:,None,None]
            x[:]=n-1.
            x[1]+=1
            x[2]-=1
            m[ARMS.index('D3_high_count_96')]=1000.
            m[ARMS.index('KEEP_GRID')]=-1000.
            choices,r,f,a=dispatch(x,b,m,h)
            self.assertEqual(f[GATE,LEVEL][:3].tolist(),[n==32,True,False])
            self.assertNotIn('D3_high_count_96',[ALL[j] for j in a.values()])
            self.assertNotIn('KEEP_GRID',[ALL[j] for j in a.values()])
            self.assertTrue(np.isfinite(r['joint6']).all())

    def test_independent_gate_and_score_gather(self):
        x,b,m,h,s=fixture()
        choices,r,f,a=dispatch(x,b,m,h)
        for j,key in enumerate(('0x6','8x6','16x6','24x6')):
            expected=np.array([sum(sorted(map(float,z[j]))[-6:])/6 for z in x])
            np.testing.assert_array_equal(r[key],expected)
        for row in range(len(x)):
            peaks=[sum(sorted(map(float,base[2]))[-6:])/6 for base in b]
            expected=sum(v<r[GATE][row] for v in peaks)>=31
            self.assertEqual(f[GATE,LEVEL][row],expected)
        available=materialize(s,choices,m,r,f,a)
        for j,(k,(lo,hi,sig,q)) in enumerate(ROUTES.items()):
            for i in range(len(s)):
                arm=a[hi if f[sig,q][i] else lo]
                self.assertEqual(choices[i,j],arm)
                self.assertEqual(available[i,ALL_IDS.index(k)],s[i,arm])

    def test_permutation_and_offset_identity(self):
        x,b,m,h,s=fixture()
        choices,r,f,a=dispatch(x,b,m,h)
        obs=materialize(s,choices,m,r,f,a)
        c,t,g,d=dispatch(x[::-1],b,m,h[::-1])
        np.testing.assert_array_equal(c,choices[::-1])
        np.testing.assert_array_equal(materialize(s[::-1],c,m,t,g,d),obs[::-1])
        for lo,hi,kind in DIAGNOSTICS.values():
            if kind!='shift_only':
                continue
            first=obs[:,ALL_IDS.index('DIAG_shift_only_'+lo+'_to_'+hi)]
            second=obs[:,ALL_IDS.index('DIAG_shift_removed_'+lo+'_to_'+hi)]
            switched=obs[:,ALL_IDS.index('SW_'+lo+'_to_'+hi)]
            np.testing.assert_allclose(first+second-s[:,a[lo]],switched,atol=1.e-12,rtol=0)

    def test_splits(self):
        for d in ('VisA','MVTec','KSDD2'):
            b,c=cohort(d,'cal')
            t=cohort(d,'test')[1]
            groups=[{s['group_id'] for s in split} for split in
                    ([s for vals in b.values() for s in vals],c,t)]
            for u,v in itertools.combinations(groups,2):
                self.assertFalse(u & v)


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2,stream=sys.stdout).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(GateTests))
    require(result.wasSuccessful() and result.testsRun==5,'policy testing')
    print('verified',hashfile(HERE_A/'policy.py'),digest(inventory()))
