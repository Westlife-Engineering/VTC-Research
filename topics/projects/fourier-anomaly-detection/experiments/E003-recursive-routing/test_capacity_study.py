"""D134. Independent dense DP vs brute force and deliberate witness corruptions."""
import copy
import random
import unittest
from capacity_study import merged_front, verify_counts
from test_tail_capacity import brute, item
from tail_capacity import analyze, ARMS


class Capacity(unittest.TestCase):
    def test_dp(self):
        rng=random.Random(1234)
        for n in range(12):
            rows=[]
            a={}
            for p in ("a","b","c"):
                group=a[p]=[]
                for j in range(5):
                    y=rng.randrange(2)
                    group.append(item(p,j,[rng.randrange(4) for _ in ARMS],y,bool(y and rng.randrange(2))))
                rows.extend(group)
                rows.append(item(p,0,[1]*4,role="calibration"))
            result=analyze(rows)
            verify_counts(rows,result)
            for arm in ARMS:
                enum=brute(rows,arm)
                for cap in (0,1,2,9):
                    front={z for z in enum if z[0]<=cap and not any(
                           v!=z and v[0]<=z[0] and v[1]>=z[1] and v[2]>=z[2] for v in enum)}
                    self.assertEqual(front,merged_front(a,arm,cap))

    def test_reject_corruption(self):
        rows=[item("a",0,[0.]*4,role="calibration"),
              item("a",1,[0.]*4),item("a",2,[1.]*4,1,True)]
        t=analyze(rows)
        verify_counts(rows,t)
        for name,k in (("products","tp"),("products","q"),("frontier","tiny_tp")):
            altered=copy.deepcopy(t)
            altered[name][0][k]+=11
            with self.assertRaises(AssertionError):
                verify_counts(rows,altered)


if __name__=="__main__":
    unittest.main()
