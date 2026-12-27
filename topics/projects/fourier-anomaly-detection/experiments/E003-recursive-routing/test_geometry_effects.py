"""Synthetic geometry tests only. No model, manifests or run metadata."""
from copy import deepcopy
from itertools import product
import io
import unittest
from unittest.mock import patch

import numpy as np
import paired as p
import geometry_effects as g


def fixture():
    samples,scores = {},{}
    rng = np.random.default_rng(42)
    for ds,name in product(("x","y"),("a","b")):
        for j in range(24):
            sid = f"{ds}{name}{j:02d}"
            role = "A" if j<4 else "calibration"
            label = int(j in (0,1))
            tiny = bool(label and j==0 and name=="a")
            # A pair of normal images shares a group in each split.
            gid = ds+name+str(2 if j==3 else 5 if j==6 else j)
            samples[sid] = dict(id=sid,dataset=ds,product=name,group_id=gid,
                                role=role,label=label,tiny=tiny)
            scores[sid] = rng.integers(-3,4,8).astype(float)
            if role=="A":
                scores[sid] += 2
    pred = {arm:{sid:(float(scores[sid][j]),"single",None,None,None) if r["role"]=="A"
                        else float(scores[sid][j]) for sid,r in samples.items()}
            for j,arm in enumerate(g.ARMS)}
    summary,details = p.quality(samples,pred,g.config(),io.StringIO())
    return samples,scores,summary,details


class TestGeometry(unittest.TestCase):
    def test_paired_half_loss(self):
        w,r,_ = np.array(list(product((0,1),repeat=3)),float).T
        # Same ten-point diagonal loss, different recovery at 011.
        x = np.stack((70-8*w-2*r,70-2*w-8*r,70-5*w-5*r,70-10*w-10*r+10*w*r))
        effects = g.decompose(x)
        np.testing.assert_array_equal(effects["half_window"],[3,-3,0,0])
        np.testing.assert_array_equal(effects["half_recovery"],[3,-3,0,-5])
        v = np.zeros((4,len(g.SPECS),8))
        u = g.SPECS.index(("own","recall"))
        v[:,u,:] = x
        v[:,u+4,:] = x
        tables = {"cells":[],"effects":[]}
        g.estimates(tables,{},v,np.ones(v.shape[:-1]))
        rows = [r for r in tables["effects"] if r["term"] in g.HALF]
        self.assertEqual(len(rows),2)
        for row in rows:
            self.assertEqual((row["mode"],row["metric"]),("own","recall"))
            self.assertEqual({k:row[k] for k in ("point","lo","hi","valid")},
                             p.interval(effects[row["term"]]))

    def test_factorial(self):
        cells = np.array(list(product((0,1),repeat=3)),float)
        w,r,l = cells.T
        z = 8-3*w+2*r+4*l-6*w*r+4*w*l+3*r*l+15*w*r*l
        effects = g.decompose(z)
        self.assertEqual(effects["WR_0"],-6)
        self.assertEqual(effects["WR_1"],9)
        self.assertEqual(effects["RL"],10.5)
        self.assertEqual(effects["WL_0"],4)
        self.assertEqual(effects["WRL"],15)
        self.assertEqual(effects["W"],-3-3+2+5)
        self.assertEqual(effects["R"],2-3+1.5+5)
        self.assertEqual(effects["L"],4+2+1.5+5)
        for key,value in effects.items():
            self.assertEqual(g.decompose(z-100)[key],value)

    def test_every_binary_cube(self):
        cube = np.array(list(product((0,1),repeat=8)),bool)
        effects = g.decompose(cube)
        x = cube.astype(int)
        for axis,i in g.BITS.items():
            others = [j for j in (1,2,4) if j!=i]
            weighted = 2*(x[:,i]-x[:,0])+2*(x[:,7]-x[:,7-i])
            weighted += sum(x[:,i+j]-x[:,j] for j in others)
            np.testing.assert_array_equal(effects[axis],weighted/6)
        self.assertEqual(effects["WRL"].min(),-4)
        self.assertEqual(effects["WRL"].max(),4)
        with self.assertRaises(ValueError):
            g.decompose(x[:,1:])

    def test_provenance(self):
        sample = dict(id="q",role="A",sha256="a"*64)
        preds = [dict(**sample,arm=a,yes=-1.,no=-float(i+1),score=float(i),selected=[],
                      hit=None,defect=None,position_hash=str(i%2)*64,active_sha=str(i//2)*64)
                 for i,a in enumerate(g.ARMS)]
        np.testing.assert_array_equal(g.batch(sample,preds),np.arange(8))
        for key,value in (("arm",g.ARMS[5]),("role","other"),("id","z"),("score",-.5),
                          ("sha256","b"*64),("active_sha","b"*64),("position_hash","c"*64)):
            bad = deepcopy(preds)
            bad[0][key] = value
            with self.assertRaises(ValueError):
                g.batch(sample,bad)
        for r in preds:
            r["active_sha"] = "0"*64
        with self.assertRaises(ValueError):
            g.batch(sample,preds)

    def test_calibration_recoil(self):
        rows = [dict(id=str(i),dataset="x",product="a",role="A",group_id=str(i),
                     label=int(i!=0),tiny=i==1) for i in range(3)]
        cal = [dict(rows[0],id="c",group_id="c",role="calibration")]
        scores = {r["id"]:np.arange(8,dtype=float)+j-1 for j,r in enumerate(rows)}
        scores["c"] = np.arange(8,dtype=float)
        rng = [np.random.default_rng(i) for i in (1,2)]
        part = g.product(rows,cal,scores,rng)
        v = g.rates(part["num"],part["den"])
        z = g.decompose(v)
        self.assertTrue((z["total"][:,:4]==0).all())
        self.assertTrue((z["total"][:,4]==100).all())
        self.assertTrue((z["total"][:,8]==-100).all())
        self.assertTrue((z["total"][:,16]==0).all())
        self.assertTrue((z["total"][:,12:16]==7).all())
        np.testing.assert_array_equal(v[:,0,0],0.)

    def test_replicates_against_paired(self):
        # Exercise the real S108 format, including equal-library contrasts,
        # an absent tiny denominator, ties, and an unbalanced group bootstrap.
        with patch.object(p,"REPS",17),patch.object(p,"BASE",18):
            inputs = fixture()
            tables = g.analyze(*inputs)
            self.assertEqual(set(tables),set(g.TABLES))
            self.assertEqual(len(tables["cuts"]),32)
            self.assertEqual(len(tables["transitions"]),6*28*4)
            self.assertTrue(all(r["valid"] in (0,17) for r in tables["cells"]))
            index = {(r["dataset"],r["product"],r["mode"],r["metric"],r["term"]):r
                     for r in tables["effects"]}
            deleted = [r for r in tables["leave_product"] if r["term"] in g.HALF]
            self.assertEqual(len(deleted),2*2*2)
            for row in deleted:
                self.assertEqual((row["mode"],row["metric"]),("own","recall"))
                kept = "a" if row["removed"]=="b" else "b"
                for key,name in (("point",kept),("all_point","ALL")):
                    self.assertAlmostEqual(row[key],index[row["dataset"],name,"own","recall",row["term"]]["point"])
                self.assertEqual(row["reversed"],int(row["point"]*row["all_point"]<0 and
                                 min(abs(row["point"]),abs(row["all_point"]))>1e-10))
            grouped = {}
            for r in tables["attribution"]:
                key = tuple(r[k] for k in ("dataset","product","mode","metric","axis"))
                grouped.setdefault(key,{})[r["cohort"]] = r["contribution"]
                self.assertEqual(r["images"],r["positive"]+r["negative"]+r["zero"])
            for key,t in grouped.items():
                self.assertAlmostEqual(t["all"],t["rescued"]+t["lost"]+t["stable"])
                self.assertAlmostEqual(t["all"],index[key]["point"])
            summary = inputs[2]
            summary["quality"][0]["recall"]["lo"] += .01
            with self.assertRaises(ValueError):
                g.analyze(*inputs)


if __name__=="__main__":
    unittest.main()
