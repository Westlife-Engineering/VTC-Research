"""Synthetic, independent finite-sample checks for G08. No model or study imports."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

import binary_offset as b


def problem(n=60, k=1, products=2, cal_n=80):
    rng = np.random.default_rng(770)
    comparisons = [dict(gate=f"g{i}",low="fg",high="A192",branch_high=["H"],ref="fg")
                   for i in range(k)]
    data = {name:{} for name in b.m.design(comparisons)}
    ids = {}
    for role,number in (("A",n),("calibration",cal_n)):
        for j in range(number):
            sid = role+str(j)
            group, prod = divmod(j,products)
            label = role=="A" and group%3>0
            if group==1 and prod==0:
                group=0
            ids[sid] = dict(id=sid,group_id=f"{role}.{prod}.{group}",dataset="VisA" if prod%2 else "MVTec",
                            product=str(prod),label=int(label),tiny=bool(label and group%3==1),role=role)
            for arm in ("fg","A192"):
                score = float(rng.integers(3)+rng.uniform(-4e-6,4e-6)+(arm=="A192")*.5)
                data[arm][sid] = b.m.Value(score,"single",arm,(),())
            for spec in comparisons:
                high = rng.random() < .5
                src = "A192" if high else "fg"
                data[spec["gate"]][sid] = b.m.Value(data[src][sid].score,"H" if high else "L",src,(),())
    return ids,data,comparisons


def naive(x, c, gids, wc, mode):
    """Rebuild all calibration copies and leave out every copy of the target group."""
    q = (lambda v:round(float(v)*16384)/16384) if mode=="quantized" else float
    hr,hi,lo = x
    hc,hic,loc = c
    cuts, alarms, means = [],[],[]
    for weights in wc:
        ix = [j for j, count in enumerate(weights) for _ in range(count)]
        def estimate(indices):
            return sum(q(hic[j])-q(loc[j]) for j in indices)/len(indices)
        def values(h,a,l,d):
            real = q(a if h else l)
            return [q(l), real, q(q(l)+h*d), q(real-h*d)]
        cal = [values(hc[j],hic[j],loc[j],estimate([z for z in ix if gids[z]!=gids[j]])) for j in ix]
        t = [sorted(column)[len(ix)-len(ix)//20-1] for column in zip(*cal)]
        d = estimate(ix)
        test = [values(h,a,l,d) for h,a,l in zip(hr,hi,lo)]
        means.append(d)
        cuts.append([t,[t[0]]*4])
        alarms.append([[[s[v]>u[v] for s in test] for v in range(4)] for u in cuts[-1]])
    return np.array(means), np.moveaxis(cuts,0,2), np.moveaxis(alarms,0,2)


class BinaryTests(unittest.TestCase):
    def test_literal_replicates(self):
        rng = np.random.default_rng(8)
        gids = [0,0,*range(1,20)]
        def values(n):
            return rng.random(n)>.5, rng.standard_normal(n),rng.standard_normal(n)
        x,c = values(12),values(21)
        wc = np.array([[1]*21,[3,3]+[0,0,0]+[1]*16,[0,0,2]+[1]*18])
        for mode in b.MODES:
            expected, cuts, calls = naive(x,c,gids,wc,mode)
            z = b.infer(x,c,gids,wc,mode)
            np.testing.assert_allclose(z["shift"],expected,atol=1e-14)
            np.testing.assert_allclose(z["cuts"],cuts,atol=1e-14)
            np.testing.assert_array_equal(z["calls"],calls)

    def test_invalid_fit_and_no_switch(self):
        off = np.array([False,False])
        x = off,np.array([10.,11.]),np.array([1.,2.])
        wc = np.array([[1,1],[2,0]])
        for mode in b.MODES:
            z = b.infer(x,x,["a","b"],wc,mode)
            self.assertTrue(np.isnan(z["cuts"][0,2:,1]).all())
            self.assertTrue(np.isfinite(z["cuts"][1,:,1]).all())
            self.assertFalse(z["calls"][:,:,0].any())
        with self.assertRaises(ValueError):
            b.infer(x,x,["a","a"],wc,"raw")

    def test_constant_offset_matches_action(self):
        high = np.array([True,True,False,False])
        x = high,np.array([3.,4.,5.,6.]),np.array([1.,2.,3.,4.])
        for mode in b.MODES:
            z = b.infer(x,x,range(4),np.ones((2,4),int),mode)
            self.assertTrue((z["shift"]==2).all())
            np.testing.assert_array_equal(z["calls"][:,1],z["calls"][:,2])
            np.testing.assert_array_equal(z["calls"][:,0],z["calls"][:,3])

    def test_rounding_ties_and_boundary(self):
        actual = np.array([.5,1.5,-.5,-1.5])/16384
        np.testing.assert_array_equal(b.quantize(actual,"quantized")*16384,[0,2,0,-2])
        h = np.array([False,True,False])
        x = h,np.array([1.e-5,1.e-6,2.e-5]),np.array([0.,1.e-6,2.e-5])
        cal = h,np.zeros(3),np.zeros(3)
        for mode,n,near in (("raw",1,2),("quantized",3,3)):
            z = b.infer(x,cal,range(3),np.ones((1,3),int),mode)
            events = list(b.ties("d","p",dict(gate="g"),mode,z,np.array(["normal","tiny","other"])))
            e = next(y for y in events if y["role"]=="A" and y["variant"]=="real")
            self.assertEqual((e["exact"],e["near"]),(n,near))
            self.assertEqual(z["calls"][0,1].sum(),3-n)

    def test_source_subset(self):
        _,_,cfg = problem(k=2)
        b.design(cfg[:1],cfg)
        for change in (dict(ref="A192"),dict(branch_high=["L"]),dict(gate="g2")):
            with self.assertRaises(ValueError):
                b.design([dict(cfg[0],**change)],cfg)

    def test_summary_vs_gate_and_transitions(self):
        args = problem()
        summary, detail, ties = b.analyze(*args)
        base = b.m.analyze(*args)[0]["rows"]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"out"
            b.save(folder,summary,detail,ties,{})
            self.assertEqual(json.loads((folder/"summary.json").read_text()),summary)
        self.assertEqual(len(ties),2*2*2*4*2)
        for row in summary["comparisons"]:
            for k in b.o.ENDPOINTS:
                moves = row["transitions"][k]
                if row["variant"]=="real":
                    self.assertEqual(moves["reproduced_rescue"],moves["rescued"])
                    self.assertEqual(moves["reproduced_loss"],moves["lost"])
                    if row["mode"]=="raw":
                        record = next(d for d in base if d["dataset"]==row["dataset"] and d["endpoint"]==k)
                        if row["threshold"]=="fixed_parent":
                            self.assertEqual(row[k],record["fixed"]["actual_minus_ref"])
                        else:
                            self.assertEqual(moves["alarms"],record["actual_alarms"])
                if row["threshold"]=="fixed_parent":
                    self.assertEqual(moves["changed_without_switch"],0)
                if row["mode"]=="quantized":
                    raw = next(a for a in summary["comparisons"] if a["mode"]=="raw" and
                               all(row[x]==a[x] for x in ("dataset","threshold","variant")))
                    self.assertAlmostEqual(row["quantization_gap"][k]["point"],row[k]["point"]-raw[k]["point"])

    @unittest.skipUnless(os.getenv("BINARY_STRESS")=="1","optional synthetic scale test")
    def test_stress(self):
        summary, detail, ties = b.analyze(*problem(n=2381,k=6,products=27,cal_n=9840))
        self.assertEqual(len(summary["comparisons"]),2*6*2*2*3)
        self.assertEqual(len(detail["products"]),27)
        self.assertEqual(len(ties),27*6*2*2*4*2)
        for row in summary["comparisons"]:
            self.assertTrue(all(row[key]["valid"] == 2000 for key in b.o.ENDPOINTS))


if __name__=="__main__":
    unittest.main()
