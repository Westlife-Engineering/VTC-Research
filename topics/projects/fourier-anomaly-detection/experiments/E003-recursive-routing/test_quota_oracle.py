"""D130. Brute force the four cases on small matched strata, including ties."""
from itertools import combinations, product
import unittest

import numpy as np
import quota_oracle as q


def choices(stage):
    blocks=[np.flatnonzero(mask).tolist() for mask in (stage.high,~stage.high)]
    return [tuple(sorted(a+b)) for a,b in product(*(combinations(g,len(g)//2) for g in blocks))]


def sample(phase,n,rng):
    return [dict(id=f"{phase}{j}",role=phase,branch=("L","H")[j%2],
                 dataset="VisA",product="x",radius=float(rng.integers(4)),
                 short=float(rng.integers(-4,4)),long=float(rng.integers(-4,4)),
                 label=int(phase=="A" and j%3!=0),tiny=bool(phase=="A" and j%3==2))
            for j in range(n)]


def brute(a,c,corner):
    cal=choices(c) if corner in ("calibration","both") else [c.base]
    query=choices(a) if corner in ("query","both") else [a.base]
    points=set()
    for mask in cal:
        scores=[c.short[j] if j in mask else c.long[j] for j in range(c.n)]
        cut=sorted(scores)[c.n-1-c.n//20]
        for rule in query:
            hits=[(a.short[j] if j in rule else a.long[j])>cut for j in range(a.n)]
            points.add(tuple(sum(h for h,z in zip(hits,v) if z) for v in (~a.y,a.y,a.tiny)))
    return {point for point in points if not any(
        z!=point and z[0]<=point[0] and z[1]>=point[1] and z[2]>=point[2] for z in points)}


class Quota(unittest.TestCase):
    def test_four_cases(self):
        rng=np.random.default_rng(42)
        for j in range(32):
            a=q.Stage(sample("A",7,rng))
            c=q.Stage(sample("calibration",7,rng))
            result,coverage=q.solve(a,c)
            self.assertEqual(c.threshold(c.base).hex(),coverage["baseline"])
            for corner in q.CORNERS:
                self.assertEqual(set(result[corner]),brute(a,c,corner))
                for v,w in result[corner].items():
                    q.verify(a,c,w,v,corner)

    def test_full_example(self):
        rng=np.random.default_rng(44)
        a=sample("A",9,rng)
        c=sample("calibration",41,rng)
        controls={"VisA":dict(max_fp=1,min_tp=3,min_tiny=2)}
        result=q.evaluate(a+c,controls)
        self.assertEqual(len(result["compact"]),4)
        self.assertEqual(len(result["witnesses"]),4)
        for row in result["products"]:
            self.assertEqual((row["cal_short"],row["nshort"]),(20,4))
            self.assertLessEqual(row["cal_over"],2)
            self.assertGreater(row["cal_over"]+row["cal_equal"],2)
        self.assertEqual(q.evaluate((a+c)[::-1],controls),result)

    def test_invalid_quota(self):
        with self.assertRaises(ValueError):
            q.checks(4,(0,1),np.array([True,True,False,False]))
        with self.assertRaises(ValueError):
            q.checks(4,(0,2,2),np.array([True,True,False,False]))
