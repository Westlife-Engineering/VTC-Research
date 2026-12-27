"""Small deterministic controls; no datasets, external services, or GPU."""
import unittest
from itertools import product
from types import SimpleNamespace

import numpy as np
import torch

from attentionqa.mass import bias,representation
from binding.factors import exact_panel,factor,interventions
from binding.panel import CS,layouts,questions,stencil,target
from dispatch import dataset_for,MMAD_SHA,MMAD,DATA
from multitask.exchange import mixture
from multitask.exchange_score import endpoints
from multitask.grade import LIVE,coverage,item
from multitask.order_score import canonical,summarize
from multitask.orders import rotate
from multitask.pool import frontier
from multitask.precision import residual32
from multitask.prior import permutation
from multitask.read import selectors
from multitask.regions import areas,cells,plan,union
from multitask.release import SOURCES
from multitask.scale import outcomes
from multitask.vqa import ABC,parse
from stageqa.stages import tiles,average,broadcast,restored
from vision.prefix import State


class ControlledFactors(unittest.TestCase):
    def test_area_and_orthogonal_cues(self):
        for size,pixels in (("large",400),("small",80)):
            for s in (1,-1):
                m = stencil(size,s)
                self.assertEqual(m.shape,(56,56))
                self.assertEqual(m.sum(),pixels)
                self.assertTrue(np.array_equal(m,m[::-1,::-1]))
        a = np.array([[target(q,c,s) for q in questions()] for c,s in CS])
        self.assertTrue(np.array_equal(a.sum(0),np.zeros(12)))
        b = a[:,::4]
        np.testing.assert_array_equal(b.T@b,4*np.eye(3))
        for y in (5,7,9):
            u = layouts(((3,y),(11,y)))
            self.assertEqual(len(set(u["both"])&set(u["neither"])),41)
            self.assertEqual(set(u["swap"]),set(u["both"]))
            np.testing.assert_array_equal(u["swap"]!=u["both"],u["marks"])

    def test_interactions(self):
        g = torch.Generator().manual_seed(1)
        x = torch.randn((4,14,12),generator=g).half()
        x[:,:,0]=0
        parts = factor(x)
        for i,(c,s) in enumerate(CS):
            torch.testing.assert_close(x[i].float(),parts[0]+c*parts[1]+s*parts[2]+c*s*parts[3])
        quant,add = exact_panel(x)
        self.assertTrue(torch.equal(add[0].double()+add[3].double(),add[1].double()+add[2].double()))
        self.assertFalse(torch.equal(quant,add))
        bands,d = interventions(x)
        self.assertAlmostEqual(sum(d[k] for k in ("main_c","main_s","interaction")),1,places=5)
        self.assertTrue(torch.equal(bands["inter"][0],bands["inter"][3]))


class Alignment(unittest.TestCase):
    def test_dataset(self):
        self.assertEqual(dataset_for(MMAD_SHA),MMAD)
        self.assertEqual(dataset_for(MMAD_SHA,MMAD),MMAD)
        with self.assertRaises(ValueError):
            dataset_for(MMAD_SHA,DATA)

    def test_no_image_perm(self):
        rows = [dict(id=f"{s}/{j}",source=s) for s in SOURCES for j in range(3)]
        x = permutation(rows)
        self.assertEqual(x,permutation(rows[::-1]))
        self.assertEqual(set(x),{u["id"] for u in x.values()})
        for r in rows:
            self.assertNotEqual(x[r["id"]]["source"],r["source"])

    def test_parse(self):
        self.assertEqual(parse("A. final D",4),"D")
        for s in ("Anomaly","abc","A1","A B C E","a"):
            self.assertIsNone(parse(s,4))
        q = dict(options=["one","two"],answer="B")
        zap = dict(scores=[1,1,7],tokens=[12],raw="B",stop="eos")
        values = item(q,zap,[11,12])
        self.assertEqual((values["tie"],values["strict"],values["hit"]),(1,0,1))

    def test_rotation(self):
        for n in (2,4):
            opts = ["red","blue","1","B or C"][:n]
            prompt = "Question: where? \n"+"".join(f"{k}. {v}\n" for k,v in zip(ABC,opts))
            q = dict(options=opts,prompt=prompt,answer="B")
            original = [0,5,1,2][:n]
            items = []
            for j in range(n):
                text,perm = rotate(q,j)
                self.assertEqual(rotate(q,j+n),(text,perm))
                self.assertEqual(j==0,text==q["prompt"])
                ans = dict(scores=[original[k] for k in perm],raw=ABC[perm.index(1)])
                items.append(canonical(q,ans,perm))
            z = summarize(q,items)
            self.assertEqual((z["all_correct"],z["content"],z["letter"],z["debiased"]),(1,1,0,1))
            np.testing.assert_array_equal(z["logits"],original)

    def test_repaired_projection(self):
        x = torch.tensor([[40000.,30000.],[10.,4.]],dtype=torch.half)
        w = torch.tensor([[1.,1.],[-.5,.5]],dtype=torch.half)
        y = torch.tensor([[float("inf"),-4980.],[14.,-3.]],dtype=torch.half)
        z,detail = residual32(x,y,torch.zeros(2),w,torch.ones_like(y))
        self.assertEqual(detail["rows"],[0])
        self.assertEqual(detail["cols"],[0])
        self.assertEqual(z[0,0].item(),70001.)
        self.assertTrue(torch.equal(z.half()[y.isfinite()],y[y.isfinite()]))


class Regions(unittest.TestCase):
    def test_rectangles_and_overlap(self):
        b = dict(width=13,height=11,gt_boxes=[[0,2,10,9],[3,4,13,8],[3,4,13,8],[0,9,1,11]])
        brute = {(x,y) for a,c,A,C in b["gt_boxes"] for x in range(a,A) for y in range(c,C)}
        self.assertEqual(union(b["gt_boxes"]),len(brute))
        self.assertEqual(sum(areas(b)),49*len(brute))
        self.assertEqual(coverage(b),{i for i,v in enumerate(areas(b,14)) if v})
        self.assertFalse(plan(dict(width=3,height=7,gt_boxes=[[0,0,3,7]]))["eligible"])
        self.assertEqual(coverage(dict(width=14,height=14,gt_boxes=[[3,1,4,2]])),{17})

    def test_intervention(self):
        b = dict(width=70,height=70,gt_boxes=[[0,0,8,8],[1,1,3,3]])
        x = plan(b)
        self.assertEqual((x["fraction"],x["occupied"],x["mirror"]),(1,1,0))
        q = torch.arange(1,197).half()[:,None]
        y = torch.zeros_like(q)
        actions = {name:v for name,ix,v in mixture(q,y,x,torch.zeros(196))}
        self.assertEqual(len(actions),12)
        for s,t in product(("full","mean"),("target","control")):
            drop,add = [actions[s+"."+a+"."+t] for a in ("drop","add")]
            self.assertTrue(torch.equal(drop+add,actions[s+".query"]))
            points = torch.where(add[:,0]>0)[0].tolist()
            self.assertEqual(sorted(cells(x[t]) if s=="full" else x[t]),points)
        self.assertTrue(torch.equal(average(actions["full.drop.target"],tiles("cpu")),actions["mean.drop.target"]))

    def test_effect_direction(self):
        a = {"query":2,"normal":-2,"drop.target":-1,"drop.control":2,"add.target":1,"add.control":-2}
        u = endpoints({k:dict(hit=int(v>0),margin=v,resp=int(v>0)) for k,v in a.items()})
        self.assertEqual((u["avg_hit"],u["avg_effect"],u["avg_excess"]),(1,3,3))
        z = outcomes(np.array(list(a.values()))[:,None])
        self.assertEqual((z["nearest"],z["average"],z["rank"]),(3,3,1))

    def test_union_cost(self):
        row = dict(arms={a:dict(selected=list(range(49))) for a in LIVE})
        def hit(name):
            return {a:dict(hit=int(name==a)) for a in ("full",*LIVE)}
        mixed = frontier(row,[hit("mean"),hit("grid")])
        self.assertEqual((mixed["gap"],mixed["union"],mixed["k49"],mixed["k98"]),(1,98,1,2))
        single = frontier(row,[hit("grid"),hit("grid")])
        self.assertEqual((single["union"],single["gap"]),(49,0))


class StagesAndDensity(unittest.TestCase):
    def test_layout(self):
        i = tiles("cpu")
        _,grid,*_ = selectors(torch.zeros(196))
        self.assertTrue(torch.equal(i,grid))
        v = torch.arange(196,dtype=torch.float32)[:,None]
        self.assertTrue(torch.equal(average(broadcast(v[:49],i),i),v[:49]))
        perm = torch.randperm(196,generator=torch.Generator().manual_seed(37))
        x = torch.arange(196*4*1280).reshape(196,4,1280)
        st = State(x,(),None,None,perm,0,392)
        self.assertTrue(torch.equal(restored(st,x).raster(),x))

    def test_duplicate_weights(self):
        # Every prefix of each repeated group must sum to exactly one unit of unmasked key weight.
        pre,k,n = 2,196,201
        m = torch.ones((2,n),dtype=torch.long)
        m[0,-1]=0
        mask = bias("discount",pre,k,m,torch.float32)
        for q in (2,3,4,5,51,108,198,200):
            z = mask[1,0,q,pre:pre+k].exp().reshape(49,4).sum(1)
            expected = (torch.arange(49)*4+pre<=q).float()
            torch.testing.assert_close(z,expected)
        self.assertTrue((mask[0,0,:,-1]==torch.finfo(torch.float32).min).all())
        for mode in ("post","visual","both"):
            w = bias(mode,pre,49,m,torch.float32)
            self.assertEqual(round(float(w[0,0,52,2].exp())),1 if mode=="visual" else 4)
            self.assertEqual(round(float(w[0,0,4,2].exp())),1 if mode=="post" else 4)
            self.assertEqual(float(w[0,0,4,5]),torch.finfo(torch.float32).min)
        t = torch.arange(196,dtype=torch.half)[:,None]
        aa,ix = representation(t,"repeat")
        bb,jx = representation(t,"raster")
        self.assertTrue(torch.equal(aa.reshape(49,4,1),bb[tiles("cpu")]))
        self.assertEqual((len(ix.unique()),len(jx.unique())),(49,196))


if __name__=="__main__":
    unittest.main()
