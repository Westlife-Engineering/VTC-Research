"""Verify Jaccard picks by enumerating all product subsets, on synthetic inputs only."""
import copy
import unittest
import normal_product_study as s


def example(n):
    data=[]
    for p in range(n):
        for role,m in (("A",11),("calibration",40)):
            for j in range(m):
                sid=f"{p}-{role}-{j:02}"
                y=int(role=="A" and j>2)
                data.append(dict(id=sid,group_id=sid,dataset="d",product=str(p),role=role,
                                 label=y,tiny=y==1 and j<5,timed=j==1 and role=="A",
                                 x=float(j if role=="calibration" else 40*(j%2==0)),
                                 r=float((j+p)%40 if role=="calibration" else 40*(p%2==0)),
                                 p=float(j)))
    return data


class Product(unittest.TestCase):
    def test_subsets(self):
        for n in (4,5,12,15):
            t=s.npolicy.analyze(example(n),reps=11)
            a=s.choices(t)
            self.assertEqual(len(a["omitted"]),2*n)
            for v in a["choices"]:
                self.assertEqual(v["higher"]+v["equal"]+v["lower"],v["total"])
                self.assertGreaterEqual(v["equal"],1)
            for tab,k in (("allocation","mask"),("products","reverse_rank"),("random","delta_num")):
                b=copy.deepcopy(t)
                b[tab][0][k]=0 if k.endswith("_rank") else b[tab][0][k]+11
                with self.assertRaises(AssertionError):
                    s.choices(b)

    def test_guard(self):
        part=[dict(positive=50,tiny=49,normal=100,r_fp=0,p_fp=2,p_tp=40,p_tiny_tp=39,r_tp=41,r_tiny_tp=40)]
        self.assertTrue(s.passes(part,dict(fp=1,tp=40,tiny_tp=40)))
        self.assertFalse(s.passes(part,dict(fp=2,tp=42,tiny_tp=40)))
        self.assertFalse(s.passes(part,dict(fp=0,tp=41,tiny_tp=39)))


if __name__=="__main__":
    unittest.main()
