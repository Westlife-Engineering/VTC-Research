"""Synthetic D106 tests. No experiment or model imports."""
from fractions import Fraction
import unittest

import numpy as np

import source_gap as sg


def row(g,role="A",y=0):
    return dict(id="id"+g,role=role,group_id=g,label=y,sha256="sha"+g,pixel_sha="pixel"+g,
                split="dev" if role==sg.ROLE else "test")


class TestSourceGap(unittest.TestCase):
    def test_ranks_and_ties(self):
        rng = np.random.default_rng(1)
        for n in (1,19,20,21,39,40,53):
            c = rng.integers(0,9,(n,len(sg.ARM))).astype(float)
            x = rng.integers(0,10,(20,len(sg.ARM))).astype(float)
            c[:,0] = 1.
            x[0,0],x[1,0] = 1.,np.nextafter(1.,2.)
            actual,bounds = sg.alarms(c,x)
            k = (19*n+19)//20
            self.assertFalse(actual[0,0])
            self.assertTrue(actual[1,0])
            for j in range(len(sg.ARM)):
                self.assertEqual(bounds[j]["first_cut"],sorted(c[:,j])[k-1])
                np.testing.assert_equal(actual[:,j],[sum(c[:,j]<v)>=k for v in x[:,j]])
            for j,op in ((-2,min),(-1,max)):
                def rank(r):
                    return op(sum(t<r[h] for t in c[:,h]) for h in (sg.X,sg.Y))
                q = sorted(rank(r) for r in c)[k-1]
                self.assertEqual(q,bounds[j]["q"])
                np.testing.assert_equal(actual[:,j],[rank(r)>q for r in x])
        x[0,0] = np.nan
        with self.assertRaises(ValueError):
            sg.alarms(c,x)

    def test_identity(self):
        a,b = row("a"),row("b",sg.ROLE)
        readings = [dict(id=b["id"],role=sg.ROLE,sha256=b["sha256"],arm=name,score=float(j))
                    for j,name in enumerate(sg.ARM)]
        np.testing.assert_equal(sg.source_matrix([b],[a],readings[::-1])[0],np.arange(len(sg.ARM)))
        for bad in (readings[:-1],readings*2,[dict(readings[0],role="A")]+readings[1:],
                    [dict(readings[0],score=np.nan)]+readings[1:]):
            with self.assertRaises(ValueError):
                sg.source_matrix([b],[a],bad)
        for key in ("id","group_id","sha256","pixel_sha"):
            with self.assertRaises(ValueError):
                sg.source_matrix([b],[dict(a,**{key:b[key]})],readings)

    def test_fixed_group_members(self):
        a = [row("a"),row("b"),row("b"),row("c"),row("c",y=1)]
        dev = [row("d",sg.ROLE),row("e",sg.ROLE)]
        calls = np.eye(7,len(sg.METHODS),dtype=bool)
        part,info = sg.simulate(a,dev,calls,np.random.default_rng(42),64,9)
        n,m,fp,total = part
        self.assertEqual((n,m),(4,2))
        self.assertEqual(info[0]["a_groups"],3)
        self.assertEqual(info[0]["movable_a"],1)
        self.assertEqual(info[0]["movable_dev"],2)
        self.assertEqual(total[4],0)
        self.assertTrue((fp[:,1:4]==1).all())
        self.assertTrue((fp.sum(1)==4).all())
        self.assertEqual(set(np.argmax(fp[:,[0,5,6]],axis=1)),{0,1,2})
        self.assertEqual((info[1]["a_only"],info[1]["a_p61_only"]),(1,1))
        part,info = sg.simulate(a,[],calls[:5],np.random.default_rng(42))
        self.assertIsNone(part)
        self.assertEqual((info[0]["included"],info[0]["a_fp"]),(0,1))

    def test_exact_standardization_and_omission(self):
        # Same counts at the two sources can mean very different rates.
        parts = {}
        for j,(n,m) in enumerate(((2,3),(3,7),(1,13))):
            fp = np.zeros((4,len(sg.METHODS)),np.int32)
            fp[:,sg.X] = [n,j%2,0,n]
            fp[:,0] = [j%2,n,1,j%2]
            total = np.full(len(sg.METHODS),n)
            parts[str(j)] = (n,m,fp,total)
        rows,leave = sg.aggregate("d",parts)
        def brute(i,omit=""):
            result,den = Fraction(0),0
            for key,(n,m,f,t) in parts.items():
                if key==omit:
                    continue
                first = int(f[i,sg.X]-f[i,0])
                second = int(t[sg.X]-t[0])-first
                result += first - Fraction(n*second,m)
                den += n
            return 100*result/den
        target = next(r for r in rows if r["arm"]=="d16" and r["estimand"]=="gap")
        self.assertEqual(target["delta_pp"],float(brute(0)))
        self.assertEqual(target["p_greater"],sum(brute(i)>=brute(0) for i in range(4))/4)
        self.assertEqual(target["p_less"],sum(brute(i)<=brute(0) for i in range(4))/4)
        for r in leave:
            if r["arm"]=="d16" and r["estimand"]=="gap":
                self.assertEqual(r["delta_pp"],float(brute(0,r["omitted"])))
        self.assertEqual(sg.correct(rows+[dict(r,dataset="e") for r in rows]),(2,46))
        self.assertEqual(target["holm_primary"],min(1.,2*target["p_two"]))

    def test_large_integer_tails(self):
        base = 10**30
        z = np.array([base,base,base+1,base+1,base+2],object)
        result = sg.statistic(z,base)
        self.assertEqual((result["p_less"],result["p_greater"],result["p_two"]),(.4,1.,.8))
        self.assertEqual(sg.statistic(np.zeros(7,dtype=object),1)["p_two"],1.)

    def test_replay_checks(self):
        samples,dev,products,old = [],[],[],{}
        for ds in ("one","two"):
            for prod in ("x","y","z"):
                meta = dict(dataset=ds,product=prod)
                key = ds+prod
                i = len(samples)
                samples.extend([dict(row(key),**meta),dict(row(key+"c","calibration"),**meta)])
                products.append((ds,prod,np.array([i]),np.array([i+1])))
                if prod!="z":
                    dev.append(dict(row(key+"d",sg.ROLE),**meta))
                for arm in sg.ARM:
                    old[ds,prod,arm] = dict(cut="0",n=1,groups=1,cal_n=1,cal_ties=1,
                                            cal_fp=0,fp=0,both_fp=0,arm_only=0,p61_only=0)
        scores = np.zeros((len(samples),len(sg.ARM)))
        prior = np.zeros((len(samples),len(sg.METHODS)),np.int8)
        prior[::2] = -1
        z = np.ones((len(dev),len(sg.ARM)))
        def analyze():
            return sg.analyze(samples,scores,products,dev,z,prior,old,lambda:None,7)
        tables = analyze()
        self.assertEqual(len(tables["products"]),72)
        self.assertTrue(all(r["a_n"]==r["dev_n"]==2 for r in tables["compact"]))
        self.assertTrue(all(r["weight"]==0 for r in tables["products"] if r["product"]=="z"))
        prior[0,-1] = 1
        with self.assertRaises(ValueError):
            analyze()
        prior[0,-1] = -1
        old["one","x",sg.ARM[0]]["cut"] = "0.1"
        with self.assertRaises(ValueError):
            analyze()


if __name__=="__main__":
    unittest.main()
