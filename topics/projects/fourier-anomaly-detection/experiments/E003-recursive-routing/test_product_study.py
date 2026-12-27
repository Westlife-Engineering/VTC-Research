import copy
import random
import unittest

import product_study as ps
import product_ceiling as core


class ProductProof(unittest.TestCase):
    def test_two_methods(self):
        rng=random.Random(42)
        for case in range(20):
            rows=[]
            for j in range(5):
                row=dict(dataset="VisA",product=f"p{j}",positive=55,normal=23,tiny=10,timed=j)
                for a in "rx":
                    h=rng.randint(2,6)
                    row.update({a+"_tiny_tp":h,a+"_tp":h+rng.randint(10,25),a+"_fp":rng.randint(0,4)})
                row.update({f"p_{k}":row[f"r_{k}"] for k in ps.METRICS})
                rows.append(row)
            result=core.analyze(rows)
            self.assertEqual(ps.verify_subsets(rows[::-1],result),32)
            for name,col in (("summary","feasible"),("witness","mask"),("by_k","feasible")):
                wrong=copy.deepcopy(result)
                wrong[name][0][col]+=100
                with self.assertRaises(AssertionError):
                    ps.verify_subsets(rows,wrong)

    def test_normal_and_anomaly(self):
        sample=[dict(label=0,tiny=False,timed=True,r=False,x=True,p=False),
                dict(label=1,tiny=True,timed=True,r=False,x=True,p=True)]
        w=dict(dataset="Y",names='["k"]',mask=1,rule="guard",objective="max_A",
               saved_A=2,saved_timed=2,tiny_tp=1,tp=1,fp=1)
        records=ps.moves({("Y","k"):sample},[w])
        self.assertEqual(len(records),6)
        self.assertEqual([(a["rescued"],a["lost"]) for a in records[:3]],[(1,0),(1,0),(0,1)])


if __name__=="__main__":
    unittest.main()
