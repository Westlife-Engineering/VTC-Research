import unittest
from itertools import product

import numpy as np

from lt import budget_carry as bc


class BudgetCarry(unittest.TestCase):
    def test_all_patterns(self):
        w,d,u,v = np.array(list(product((0,1), repeat=4)),dtype=np.uint8).T
        groups,counts,span = bc.split(w,d,u,v)
        self.assertTrue(all(g["n64"]==4 and g["wide_only16"]==g["div_only16"]==1 for g in groups))
        self.assertEqual((counts["wide_up"],counts["wide_down"]),(4,4))
        self.assertEqual(set(span["shift"]),{-2,-1,0,1,2})
        self.assertTrue(np.array_equal(span["shift"],span["wide"]-span["div"]))
        for j,name in enumerate(bc.STATES):
            self.assertEqual(np.abs(span["from_"+name]).sum(),2)
            self.assertTrue(np.all((2*w+d)[span["from_"+name]!=0]==j))

    def test_direction(self):
        x = np.array([[1,1,1,0],[0,0,1,0],[0,1,1,0],[1,0,0,1]])
        groups,p,y=bc.split(*x.T)
        self.assertEqual([g["net"] for g in groups],[1,1,-1,1])
        self.assertEqual([p[z] for z in ("wide_up","wide_down","div_up","div_down")],[2,1,1,2])
        self.assertEqual(list(y["shift"]),[1,1,2,-2])
        self.assertEqual(int(y["gap16"].sum()),2)

    def test_reject_pair(self):
        q=np.array([0,1])
        for bad in (np.array([0]),np.array([-1,1]),np.array([np.nan,1])):
            with self.assertRaises(ValueError):
                bc.split(q,bad,q,q)

    def test_identity(self):
        r=dict(arch="m512",mode="base",step="384",k="16",panel="dev1",product="toy",
               group_id="x",visibility="visible")
        r.update({a+"_"+b:"1" for a in ("wide","div") for b in ("singles","joint_strict","vis_alarm")})
        for change,error in (({},"duplicate"),(dict(k="64",product="a"),"identity"),
                             (dict(k="64",wide_singles=""),"case field")):
            with self.assertRaisesRegex(ValueError,error):
                bc.unpack([r,{**r,**change}],("base",))
