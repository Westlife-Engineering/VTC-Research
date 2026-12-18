"""Synthetic checks of P25 switch reporting. No new conditional decisions."""
from collections import Counter
import unittest
import numpy as np
import rs_switch as x
import rs_switch_report as r


class Checks(unittest.TestCase):
    def test_inventory(self):
        ds=[x.describe(i)for i in range(7310)]
        self.assertEqual(Counter(d['family']for d in ds),{'lambda':1360+34,'state':340,'joint':5576})
        self.assertEqual(sum(d['old']>=0 for d in ds),210)
        for i,d in enumerate(ds):
            self.assertEqual(i,ds[d['reverse']]['reverse'])
        self.assertEqual(len(x.SIGNALS)*len(ds)*16400,599420000)
        self.assertTrue(all(k in x.h.PANEL for k in ['raw','omit27','spare_iso_omit']))
        self.assertEqual(sum(x.SLICES[j][1]-a for j,(a,_) in enumerate(x.SLICES)),7310)

    def test_zero(self):
        u=x.NUM['RS000','D1_neighbors_10']
        self.assertEqual(x.describe(u)['family'],'lambda')
        self.assertEqual(x.describe(x.NUM['RS000','X_RO_2_FO'])['family'],'joint')
        self.assertEqual(x.describe(x.NUM['X_RO_2_FO','X_RO_2_FR'])['family'],'state')

    def test_real_intervals(self):
        grid=np.array([-2.,0.,.5,np.nextafter(.5,1),2.,np.inf])
        for a in range(len(grid)):
            for b in range(a,len(grid)):
                l,h,_=r.bounds(grid,a,b)
                t,k=r.midpoint(grid,a,b)
                self.assertTrue(float(l)<t<=float(h) and a<=k<=b and np.isfinite(t))

    def test_groups(self):
        a=x.describe(x.NUM['X_RO_2_ZO','X_RO_8_ZO'])
        b=x.describe(x.NUM['RS000','RS001'])
        self.assertEqual(r.pools(a),['all','lambda','old'])
        self.assertIn('both_out',r.pools(b))
        table=[dict(pair=1,state=3,condition='raw',first=2,width=1.2),
               dict(pair=0,state=5,condition='raw',first=4,width=1.2)]
        chosen=list(r.choose(table,[a,b]))
        self.assertEqual(len(chosen),2)
        self.assertEqual(chosen[0][0]['pair'],0)
        self.assertEqual(chosen[0][1],['all_raw','lambda_raw'])

    def test_reduction(self):
        key=next(iter(x.OLD))
        prev={'summary':np.arange(210)[:,None]}
        old={'line':np.array([key]),'state':np.array([127])}
        new={'line':np.array([key]),'state':np.array([127]),'summary':np.array([[0]])}
        self.assertEqual(x.valid_overlap(new,key,key+1,prev,old),1)
        new['state'][0]=126
        with self.assertRaises(Exception):
            x.valid_overlap(new,key,key+1,prev,old)


if __name__=='__main__':
    unittest.main(argv=['test_rs_switch.py'])
