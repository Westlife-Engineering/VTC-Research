"""Check PF's exposure, sign conventions, controls for relative supervision and factorization."""
from collections import Counter
from itertools import product
import unittest

import numpy as np
import torch

from amend.design import index,desired
from amend.panel import SETS
from attentionqa.mass import representation,group_indices
from attributelearn.design import objective,LOSSES,schedule
from attributelearn.factors import crossed,head_split
from attributelearn.geometry import component,SPLITS,KEYS,AXES,analyze,whole
from learnmerge.pooling import Fusion


class Attributes(unittest.TestCase):
    def test_schedule(self):
        for f in range(3):
            jobs = schedule(f)
            self.assertEqual(jobs,schedule(f))
            train = [c for c in SETS if c not in SPLITS[f]]
            cnt = Counter()
            for e,c,field,j,g,rows in jobs:
                self.assertIn(c,train)
                self.assertEqual([component(z,field) for z,r in rows],[0,0,1,1])
                other = "where" if field=="kind" else "kind"
                self.assertEqual([component(z,other) for z,r in rows],
                        [0,1,0,1] if g=="cross" else [int(g[-1])]*4)
                for code,r in rows:
                    cnt[e,c,field,j,code,r] += 1
            self.assertEqual(cnt,Counter(product(range(2),train,("kind","where"),range(2),range(4),range(3))))

    def test_objective(self):
        d = torch.tensor([[1.,2.],[-.4,-1.2]],requires_grad=True)
        t = d.detach().clone()
        for a in LOSSES:
            x,y = (objective(z,a,t) for z in (d,d+4))
            if a=="point":
                self.assertLess(x,y)
            else:
                torch.testing.assert_close(x,y)
            torch.testing.assert_close(x,objective(-d.flip(0),a,-t.flip(0)))
            torch.testing.assert_close(x,objective(d.flip(1),a,t.flip(1)))
            g, = torch.autograd.grad(x,d)
            self.assertTrue(torch.isfinite(g).all())
        self.assertEqual(objective(d,"teacher",t).item(),0.)
        self.assertGreater(objective(d,"selective"),objective(d,"contrast"))
        self.assertLess(objective(t*2,"contrast"),objective(t,"contrast"))

    def test_joint_order(self):
        data = {}
        for code,k in product(range(4),range(3)):
            d = {}
            for key in KEYS:
                i = index(key,desired(key,code))
                z = [0.]*4
                z[i] = 4.
                d[key] = dict(raw="ABCD"[i],scores=z,stop="eos")
            data[code,k] = d
        self.assertEqual(whole(data)["all_six"],12)
        for axis in AXES:
            g,v = analyze(data,axis)
            self.assertEqual((g["hit"],g["direction"],g["four"]),(24,18,18))
            self.assertEqual(g["effect"],2 if axis.startswith("joint") else 4)
            self.assertTrue(all(g[k]==0 for k in ("offset","order","interaction","other","within_rms")))
            self.assertTrue(np.all(v["hit"]))

    def test_factors(self):
        gen = torch.Generator().manual_seed(512)
        v = torch.randn(196,32,generator=gen)
        mean,ix = representation(v,"mean")
        op = Fusion()
        self.assertTrue(torch.equal(op(v)[0],mean))
        with torch.no_grad():
            for net in (op.row,op.axis):
                net[-1].weight.normal_(generator=gen)
            y,_ = op(v)
            sub = head_split(op)
            self.assertTrue(torch.equal(op(v)[0],y))
            z = crossed(v,mean,y)
            torch.testing.assert_close(z["size"].norm(dim=1),y.norm(dim=1))
            torch.testing.assert_close(z["direction"].norm(dim=1),mean.norm(dim=1))
            torch.testing.assert_close(z["energy"].square().sum(1),
                v[group_indices(v.device)].square().sum(2).mean(1))
            for m in sub.values():
                self.assertTrue(torch.equal(ix,m(v)[1]))
                self.assertFalse(torch.equal(m(v)[0],mean))
