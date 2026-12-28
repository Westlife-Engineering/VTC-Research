"""Independent algebra and invariants for A10f."""
import math
import unittest
from itertools import product

from lt import gradient_cancellation as gc


def fixture():
    out = []
    for a,m,f,(l,h) in product(gc.ARCHES,gc.MODES,gc.FIELDS,gc.PERIODS):
        b=h-l+1
        for j,g in product(range(gc.FIELDS[f]),sum(gc.SIDES,())):
            nt=4*b//gc.FIELDS[f]
            n={"normal":2*b,"invisible":2*b,"truth":nt,"other":4*b-nt}[g]
            effect = b*.01*(1 if j%2 else -1)
            if g in gc.SIDES[0]:
                effect *= (m!="positive")
            else:
                effect *= -.75*(m in ("positive","both"))
            out.append(dict(arch=a,trajectory=m,field=f,label=f"A10-{m}-{a}",first=l,last=h,
                            code=str(j),group=g,n=n,lower=n+.5+effect,ce_lower=n+.25,
                            raise_mass=.5,ce_raise=.25))
    return out


class Cancellation(unittest.TestCase):
    def test_norms(self):
        self.assertEqual(gc.cancellation([1,2],[-1,-2])["cancel_l1"],1)
        self.assertAlmostEqual(gc.cancellation([1,2],[-1,-2])["cosine"],-1)
        v=gc.cancellation([1,0],[0,1])
        self.assertAlmostEqual(v["cancel_l2"],1-math.sqrt(.5))
        self.assertEqual(v["cancel_l1"],0)
        self.assertIsNone(gc.cancellation([0],[0])["cancel_l2"])
        self.assertIsNone(gc.cancellation([1],[0])["cosine"])

    def test_sign(self):
        self.assertAlmostEqual(gc.shift(dict(lower=0,raise_mass=.3,ce_lower=.1,ce_raise=0)),-.4)

    def test_balanced(self):
        summaries,details=gc.aggregate(reversed(fixture()))
        self.assertEqual((len(summaries),len(details)),(80,480))
        for r in summaries:
            both=r["trajectory"]=="both"
            self.assertAlmostEqual(r["cancel_l2"],6/7 if both else 0)
            self.assertEqual(r["cosine"] is not None,both)

    def test_malformed(self):
        for key,value in (("label","q"),("group","wrong"),("lower",float("inf")),("n",0),("raise_mass",1)):
            with self.subTest(key=key):
                rows=fixture()
                rows[0][key]=value
                with self.assertRaises((AssertionError,ValueError,RuntimeError,KeyError)):
                    gc.aggregate(rows)
        rows=fixture()
        with self.assertRaises((AssertionError,ValueError,RuntimeError)):
            gc.aggregate(rows+[rows[0]])
