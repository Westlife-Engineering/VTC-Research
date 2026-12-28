"""Z10 independent geometry, controls, pairing and deployment-contract checks."""
import unittest

import numpy as np
import torch

from lt import grid_amplify_audit as a


def case():
    questions,arm = {},{}
    for f,options in dict(vis=["Yes","No"],loc=[*a.z8.Q,a.z8.NONE],type=["AK","QS",a.z8.NONE],
                          binding=["AK@upper-left",a.z8.NONE]).items():
        letters = "ABCDE"[:len(options)]
        questions[f] = dict(answer="A",question_id=f,option_ids=dict(zip(letters,options)),target=0,letters=letters)
        arm[f] = dict(pred="A",option_order=options,logits=[2.]+[1.]*(len(options)-1))
    return dict(visibility="visible",questions=questions,mask_pixels=400),arm


class GridAmplifyAudit(unittest.TestCase):
    def test_assignment(self):
        for k in (16,64):
            idx = torch.arange(k)
            axy = a.coordinates(idx,"native")
            torch.testing.assert_close(axy[0],torch.full((2,),-15/16,dtype=torch.float64))
            self.assertEqual(a.geometry(idx)["y"],k/256-1)
            perm = a.coordinates(idx,"permute")
            torch.testing.assert_close(perm,axy[list(a.grid.donors(k))])
            self.assertTrue((perm!=axy).any(1).all())
            self.assertEqual(a.geometry(idx)["quadrant"],None)
            self.assertTrue(torch.equal(axy,a.coordinates(idx,"center")+a.coordinates(idx,"mean")))
            with self.assertRaises(ValueError):
                a.geometry(idx.flip(0))

    def test_cpu_replay_and_tamper(self):
        rng = torch.Generator().manual_seed(42)
        for k in (16,64):
            z = torch.randn((k,3584),generator=rng).bfloat16()
            idx = torch.randperm(256,generator=rng)[:k].sort().values
            for mode in a.MODES:
                out,info = a.grid.edit(z,idx,mode)
                sha = a.k1.rs.signature(out)
                delta,d = a.verify(z,idx,mode,(info,sha))
                self.assertLess(d["max_replay_error"],1e-9)
                self.assertLess(d["max_abs_norm"],.005)
                self.assertEqual(torch.equal(out,z),mode=="identity")
                self.assertEqual(d["held"],k if mode=="identity" else 0)
                with self.assertRaises(ValueError):
                    a.verify(z,idx,mode,(info,"wrong"))
                info["measurements"][0][5] += 1e-4
                with self.assertRaises(ValueError):
                    a.verify(z,idx,mode,(info,sha))
            centered = torch.cat([torch.arange(k//2),torch.arange(256-k//2,256)])
            delta,d = a.verify(z,centered,"mean")
            self.assertEqual((d["held"],d["ideal"]),(k,0))
            self.assertLess(float(delta.abs().max()),1e-12)

    def test_frozen_layout(self):
        ref,q = {"idx":[0]},dict(idx=[1],feature_sha256="a",meta=dict(name="wide"))
        old = ([ref,q],[1])
        info = dict(mode="native",original="a")
        edited = dict(q,feature_sha256="b",meta=dict(q["meta"],grid_amplify=info))
        t = dict(slots=[ref,edited],positions=[1])
        self.assertEqual(a.layout(t,old,"native"),(info,"b"))
        for bad in (dict(t,positions=[2]),dict(t,slots=[{},edited]),
                    dict(t,slots=[ref,dict(edited,idx=[2])])):
            with self.assertRaises(ValueError):
                a.layout(bad,old,"native")

    def test_metrics(self):
        row,p = case()
        geo = dict(quadrant=a.z8.Q[1])
        self.assertIn("mean_wrong",a.subsets(row,geo))
        self.assertTrue(a.metrics(row,p,geo)["joint_strict"])
        p["loc"].update(pred="E",logits=[1.,2.,1.,1.,3.])
        m = a.metrics(row,p,geo)
        self.assertTrue(m["follow_mean_strict"])
        self.assertFalse(m["follow_mean"] or m["loc_hit"] or m["singles"])
        p["loc"].update(pred="A",logits=[2.,2.,1.,1.,1.])
        m = a.metrics(row,p,geo)
        self.assertTrue(m["loc_hit"] and m["loc_tied"])
        self.assertFalse(m["joint_strict"] or m["follow_mean_strict"])
        self.assertNotIn("follow_mean",a.metrics(row,p,dict(quadrant=None)))

    def test_effect_tables(self):
        row,arm = case()
        row.update(view_id="v1",group_id="g1",category="p")
        rows = {"dev1":[row],"dev2":[dict(row,view_id="v2",group_id="g2",category="q")]}
        other = dict(arm,loc=dict(arm["loc"],pred="E",logits=[1.,2.,1.,1.,3.]))
        pred = {(k,m):arm if m in ("native","z8_grid") else other
                for k in (16,64) for m in (*a.MODES,"z8_grid")}
        geo = {(k,v):dict(quadrant=a.z8.Q[0] if v=="v1" else None)
               for k in (16,64) for v in ("v1","v2")}
        eff = a.performance(rows,pred,geo,20,42)
        main = [r for r in eff if (r["k"],r["panel"],r["subset"],r["before"],r["after"],r["metric"])
                ==(16,"pooled","visible","permute","native","loc_strict")]
        self.assertEqual(len(main),2)
        self.assertTrue(all(r["delta"]==1 and r["up"]==r["n"]==2 for r in main))
        self.assertTrue(any(r["subset"]=="mean_axis_tie" and r["reps"]==0 for r in eff))

    def test_bootstrap(self):
        rows = [dict(group_id=i,category=i//2) for i in range(4)]
        x = np.zeros((4,1,9))
        x[:2,0,1],x[2:,0,2] = 1.,1.
        results = [r for r in a.paired({},rows,["loc_hit"],x,200,42)
                   if (r["before"],r["after"])==("permute","native")]
        self.assertEqual([r["cluster"] for r in results],["group","product"])
        for r in results:
            self.assertEqual((r["n"],r["products"],r["up"],r["down"],r["delta"]),(4,2,2,2,0))
        self.assertEqual((results[1]["lo"],results[1]["hi"]),(-1,1))


if __name__=="__main__":
    unittest.main()
