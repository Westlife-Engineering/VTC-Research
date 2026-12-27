"""Independent synthetic checks for D99. No study or manifest I/O."""
from itertools import product
import unittest

import numpy as np

import minimal_pool as m


class MinimalPool(unittest.TestCase):
    def test_thresholds_and_sign(self):
        # Endpoints are counted as successes internally, including normal TN.
        den = (199,51,49,100,50,50)
        raw = (5,39,33,9,47,41)
        correct = m.display(raw,den)
        self.assertEqual(m.display(m.floors(correct,den),den),(6,38,33,10,46,40))
        self.assertEqual(m.floors((0,)*6,den),(0,)*6)

    def test_same_actions_both_datasets(self):
        # Each database alone admits a perfect singleton, but the two differ.
        masks = (1,6,2,8,48,16)
        bits = {"a":7,"b":56,"c":7}
        hits = m.enumerate_pools(bits,masks,tuple(bits))
        floor = (1,2,1)*2
        self.assertEqual(m.minimum(hits,tuple(bits),floor),[("a","b"),("b","c")])
        self.assertEqual(m.minimum(hits,("a","c"),floor),[])
        self.assertEqual(m.minimum(hits,("a","b"),(1,2,1,0,0,0)),[("a",)])
        row = m.describe(("a","b"),hits,bits,masks,floor,floor)
        self.assertEqual(row["anchor"],"a")
        self.assertEqual((row["can_rescue"],row["at_risk"]),(3,3))
        self.assertEqual((row["min_rescues"],row["min_protected"],row["max_errors"]),(3,3,0))
        bad = m.describe(("a","c"),hits,bits,masks,floor,floor)
        self.assertFalse(bad["feasible"])
        self.assertIsNone(bad["min_rescues"])
        self.assertIn("MVTec_tp:2",bad["shortfall"])

    def test_exact_union_and_tolerance_by_exhaustion(self):
        rng = np.random.default_rng(42)
        y = np.array([False,True,True,True]*2)
        t = np.array([False,True,True,False]*2)
        ds = np.repeat(m.DS,4)
        masks = [(ds==d) & mask for d in m.DS for mask in (~y,y,t)]
        def profile(z):
            return tuple(int(z[ix].sum()) for ix in masks)
        for _ in range(16):
            calls = rng.integers(2,size=(len(y),3)).astype(bool)
            correct = calls == y[:,None]
            arms = ("x","y","z")
            bits,scope,den = m.encode(dict(zip(arms,correct.T)),y,t,ds)
            pool = m.enumerate_pools(bits,scope,arms)
            # Enumerate the attainable answers on each row. Equal decisions collapse.
            choices = [set(row) for row in correct]
            decisions = np.array(list(product(*choices)),bool)
            high = np.any(decisions,axis=0)
            low = np.all(decisions,axis=0)
            self.assertEqual(pool[arms],profile(high))
            for _ in range(6):
                floor = tuple(int(rng.integers(n+1)) for n in den)
                feasible = [v for v in decisions if all(a>=b for a,b in zip(profile(v),floor))]
                row = m.describe(arms,pool,bits,scope,den,floor)
                self.assertEqual(row["feasible"],int(bool(feasible)))
                if not feasible:
                    self.assertIsNone(row["max_errors"])
                    continue
                base = correct[:,arms.index(row["anchor"])]
                self.assertEqual(row["can_rescue"],int((high & ~base).sum()))
                self.assertEqual(row["at_risk"],int((base & ~low).sum()))
                self.assertEqual(row["min_rescues"],min(int((v & ~base).sum()) for v in feasible))
                self.assertEqual(row["min_protected"],min(int((v & base & ~low).sum()) for v in feasible))
                self.assertEqual(row["max_errors"],max(int((high & ~v).sum()) for v in feasible))
                for d in m.DS:
                    for name,mask in (("normal",~y),("positive",y),("tiny",t)):
                        optimal = min(int((v & ~base & (ds==d) & mask).sum()) for v in feasible)
                        self.assertEqual(row[d+"_need_"+name],optimal)

    def test_nested_slots(self):
        # Tight tiny guard forces two repairs despite one spare TP slot.
        best, ref, floor = (2,4,2)*2, (2,2,0)*2, (2,3,2)*2
        row = m.tolerance(best,ref,(0,0,0)*2,floor)
        self.assertEqual(row["min_rescues"],4)
        self.assertEqual(row["max_errors"],2)
        self.assertEqual(row["min_protected"],6)
        # TP can be tighter than the dedicated tiny threshold.
        row = m.tolerance(best,ref,ref,(2,4,0)*2)
        self.assertEqual(row["VisA_need_tiny"],2)
        self.assertEqual(row["max_errors"],0)

    def test_both_guards_and_minimal_sets(self):
        masks, den = (1,6,2,8,48,16), (1,2,1)*2
        bits = {a:7 for a in m.ARMS}
        bits[m.M] = 56
        bits[m.P] = 7
        compact,details,limits = m.summarize(bits,masks,den)
        self.assertEqual(limits["both"],den)
        table = {(r["guard"],r["family"]):r for r in compact}
        self.assertEqual(table["P61","cheap5"]["min_k"],1)
        self.assertEqual(table["P61","cheap5"]["n_min"],5)
        self.assertIsNone(table["both","cheap5"]["min_k"])
        self.assertEqual(table["both","timed6"]["min_k"],2)
        self.assertEqual(table["both","timed6"]["n_min"],5)
        self.assertEqual(table["both","timed6"]["essential"],m.M)
        self.assertEqual(sum(r["timed_pair"] for r in details),42)
        self.assertEqual(len({(r["guard"],r["pool"]) for r in details}),len(details))

    def test_source_validation(self):
        masks,den = (1,6,2,8,48,16),(1,2,1)*2
        bits = {"x":63}
        rows = [dict(dataset=d,pool="p",fixed_id=a,kind=kind,fp="0",tp="2",tiny_tp="1",
                     normal="1",anomaly="2",tiny="1") for d in m.DS
                for a,kind in (("x","fixed"),("","decision"))]
        args = ({"p":["x"]},bits,masks,den)
        self.assertEqual(m.crosscheck(rows,*args),4)
        for broken in (rows[:-1],rows+rows[:1],[dict(rows[0],fp=1),*rows[1:]]):
            with self.assertRaises(ValueError):
                m.crosscheck(broken,*args)

    def test_timing_availability(self):
        timed = (*m.TIMED,m.P)
        times = [dict(arm=a,dataset="mixed",observations=400,images=200,
                      p50={"point":100.},p95={"point":150.}) for a in timed]
        quality = [dict(arm=a,dataset=d,numerator=dict(fpr=0,recall=2,tiny_recall=1),
                        denominator=dict(fpr=1,recall=2,tiny_recall=1))
                   for a,d in product(timed,m.DS)]
        summary = dict(split="A",timing=times,quality=quality,design={"timed_arms":timed})
        args = ({a:63 for a in (*m.ARMS,m.P)},(1,6,2,8,48,16),(1,2,1)*2)
        table = m.arms_table(summary,*args)
        self.assertEqual([r["arm"] for r in table if r["p50_ms"] is None],list(m.EXTRA))
        quality[0]["numerator"]["recall"] = 1
        with self.assertRaises(ValueError):
            m.arms_table(summary,*args)


if __name__ == "__main__":
    unittest.main()
