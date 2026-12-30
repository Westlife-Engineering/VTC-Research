import unittest
import numpy as np
from e002.inc_normal_axis_check import overlap,sensitivity,w


def side(mask,d):
    return dict(eligible=np.array(mask),**{a+"_natural_cos":np.array(d) for a in w.op.AXES})


class Joint(unittest.TestCase):
    def test_common(self):
        n,v = side([1,1,0,0],[.3,-1,1,1]),side([1,0,1,0],[.1,1,1,1])
        p = overlap(n,v)
        self.assertAlmostEqual(p["a"],.2)
        self.assertEqual([p[k] for k in ("common","neither","visible_only","normal_only")],[1]*4)

    def test_empty(self):
        z = overlap(side([0,1],[1,.5]),side([1,0],[.1,.2]))
        self.assertIsNone(z["a"])
        rows = [dict(pair_id=i,product=i,model=m,support=s,region=g,
                     **(z if i==0 and g=="t" else overlap(side([1],[.5 if g=="t" else .25]),side([1],[.1]))))
                for i in range(5) for m in ("ad","qwen") for s in ("R1","R2") for g in "tp"]
        result = list(sensitivity(rows))
        self.assertEqual(len(result),60)
        for rec in result:
            self.assertEqual(rec["omitted"],1)
            self.assertEqual(rec["n"],4)
            if rec["term"]=="E":
                self.assertAlmostEqual(rec["value"],.25)
