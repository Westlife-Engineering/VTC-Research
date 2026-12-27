"""Unit controls for the symmetry, letter ordering and attention interventions in MR–NB."""
import unittest

import numpy as np
import torch

from causalqa.priming import visibility
from identical.count import count,split
from identical.freeze import prompts
from identical.grade import contrast
from offsetqa.paired import evaluate
from responsefield.differential import differentials,projected
from responsefield.estimate import center,fit,profiles,relative,strength,top,N,HOLD
from responsefield.probe import design
from responsefield.reapply import choices,replace,TASKS
from responsefield.steps import move
from multitask.release import TASKS as NAMES


class Response(unittest.TestCase):
    def test_fit(self):
        x = design("unit-0")
        self.assertTrue(np.array_equal(x,design("unit-0")))
        self.assertFalse(np.array_equal(x,design("unit-0",1)))
        rng = np.random.default_rng(11)
        b = center(rng.normal(size=(49,4)))
        y = x@b
        beta = fit(x,y)
        np.testing.assert_allclose(beta,b,atol=1e-12)
        np.testing.assert_allclose(strength(beta),strength(beta[:,[2,1,3,0]]))
        self.assertAlmostEqual(relative(x[N:]@beta,y[N:]),1.)
        self.assertAlmostEqual(relative(-y,y),-3.)
        self.assertEqual(len(np.unique(np.vstack([x,-x]),axis=0)),2*(N+HOLD))

    def test_odd_components_only(self):
        x = design("block")
        x0 = np.random.default_rng(1).normal(size=(49,3))
        # Snapshot the exact first-order term. The even term cancels under complement.
        def response(v):
            d = (v+1)/2
            return {"scores":[d@x0+5.+np.array([v[0]*v[2],0.,v[3]*v[5]])]}
        rec = dict(runs=[[response(v),response(-v)] for v in x],
                   base=dict(query=response(np.ones(49)),normal=response(-np.ones(49))))
        q = dict(id="t",answer="B",options=list("abc"))
        p = profiles(rec,dict(questions=[q]),x)["t"]
        np.testing.assert_allclose(p["b"],center(x0),atol=1.e-12)
        np.testing.assert_allclose(p["signed"],x0[:,1]-(x0[:,0]+x0[:,2])/2,atol=1.e-12)
        r = profiles(rec,dict(questions=[dict(q,answer="A")]),x)["t"]
        np.testing.assert_array_equal(p["weight"],r["weight"])

    def test_paths(self):
        torch.manual_seed(1)
        q = torch.randn(49,6).half()
        b = torch.randn(49,6).half()
        s = torch.tensor(design("control")[0]).unsqueeze(1)
        a,c = move(q,b,s,1)
        self.assertTrue(torch.equal(a,torch.where(s>0,q,b)))
        self.assertTrue(torch.equal(c,torch.where(s>0,b,q)))
        a,c = move(q,b,s,4)
        torch.testing.assert_close(4*(a.float()-c.float()),s*(q.float()-b.float()),atol=.005,rtol=.001)

    def test_linear_derivative(self):
        torch.manual_seed(28)
        x = torch.randn(6,11,requires_grad=True)
        b = torch.randn(6,11)
        raw = torch.randn(6,4,11)
        z = torch.einsum("ij,ikj->k",x,raw)
        g = differentials(z,x)
        h = projected(g,x.detach()-b)
        truth = torch.einsum("ij,ikj->k",x.detach()-b,raw)
        torch.testing.assert_close(h.sum(0),truth-truth.mean(),atol=1.e-5,rtol=1.e-5)
        self.assertIsNone(x.grad)

    def test_selection_and_swaps(self):
        r = dict(id="A",questions=[dict(task=t) for t in NAMES[:5]])
        rng = np.random.default_rng(91)
        w = {k:rng.random(49) for k in (*TASKS,"shared","oracle_box","b16")}
        selected = choices(r,{"A":("p",w)},{"A":("p",w)})
        np.testing.assert_array_equal(selected["own"],selected["transfer"])
        self.assertEqual(len(set(selected["random"].ravel())),7)
        q = torch.arange(49).float()[:,None]
        b = q+50
        pos = torch.arange(49)*3
        idx = torch.tensor(selected["own"])
        arms = {k:(v,u) for k,v,u in replace(q,b,pos,idx)}
        self.assertTrue(torch.equal(arms["short"][0],q[idx]))
        self.assertTrue(torch.equal(arms["control"][1],pos[idx]))
        self.assertTrue(torch.equal(arms["drop"][0]+arms["add"][0],(q+b).expand(5,-1,-1)))
        self.assertTrue(torch.equal((arms["add"][0]-b).ne(0).sum(1),torch.full((5,1),7)))


class CommonText(unittest.TestCase):
    def test_views(self):
        group = [(1,"A"),(1,"B"),(2,"A"),(3,"A")]
        self.assertEqual(count(group),(2,{1,2,3}))
        self.assertEqual(count(group[:2]),(0,set()))
        a,b = prompts("Question: Q? \n",("good","bad","other"),"bad","good")
        self.assertEqual(a["targets"],["B","A"])
        self.assertEqual(b["targets"],["A","B"])
        self.assertEqual(split(dict(b,answer="A"))[2],"bad")

    def test_additive_shift(self):
        v = np.array([[[2.,1.,0.],[1.,2.,0.]],[[1.,2.,0.],[2.,1.,0.]]])
        truth = [[0,1],[1,0]]
        a,y = evaluate(v,truth)
        b,z = evaluate(v+np.array([[[0.,0.,5.]],[[5.,0.,0.]]]),truth)
        np.testing.assert_array_equal(y,z)
        self.assertEqual(a["four"],1)
        self.assertEqual(b["four"],0)
        self.assertEqual(b["sepboth"],1)
        self.assertEqual(b["two"],0)
        tied,_ = evaluate(v*0.,truth)
        self.assertEqual(tied["ties"],4)
        self.assertEqual(tied["correct"],0)
        self.assertEqual(tied["sepboth"],0)

    def test_letter_decode(self):
        views = prompts("Question: test \n",["red","green","x"],"red","green")
        def arm(i):
            seq = [dict(tokens=[ord(v["targets"][i])],stop="eos",raw=v["targets"][i],
                        scores=[int(k==v["targets"][i]) for k in "ABCDE"]) for v in views]
            return dict(arms={"a":dict(answers=seq)})
        result = contrast(dict(views=views),dict(cases=[arm(0),arm(1)]),"a",list(map(ord,"ABCDE")))
        for k,value in (("four",1),("hits",4),("evidence",1.),("bias",0.),("stable",2),("flip",2)):
            self.assertEqual(result[k],value)

    def test_attention_keys(self):
        mask = torch.ones(2,21,dtype=torch.int64)
        mask[0,19:]=0
        starts = [3,4]
        pre = [10,11]
        extra = [[5,9],[8,9]]
        a = visibility(starts,pre,4,mask,torch.half,extra)
        self.assertEqual(a.shape,(2,1,21,21))
        for i in range(2):
            for q in range(21):
                for k in range(21):
                    prior = pre[i]<=q<pre[i]+4 and starts[i]<=k<pre[i] and k not in extra[i]
                    self.assertEqual(a[i,0,q,k]==0,bool(k<=q and mask[i,k] and not prior))


if __name__=="__main__":
    unittest.main()
