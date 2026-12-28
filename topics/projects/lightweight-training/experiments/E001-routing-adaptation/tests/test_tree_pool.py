"""M4. Independent tiny-forest enumeration and CPU slot checks."""
import itertools
import json
import unittest

import numpy as np
import torch

from lt import tree_pool as tp
from lt.evidence import add_evidence
from lt.routes_merge import merge_slot


def pair(flat=False):
    rng = torch.Generator().manual_seed(72)
    z = torch.randn((256,29),generator=rng).bfloat16()
    q = dict(z=z,hw=(16,16))
    if flat:
        z.zero_()
    p = tp.Routes(q,[q])
    p.wide = ([0.]*256 if flat else torch.rand(256,generator=rng).tolist())
    return p


class TreePool(unittest.TestCase):
    def test_full_enumeration(self):
        opts = [(0,0,0,0,0),*((1,*xs) for xs in itertools.product((0,1),repeat=4))]
        rng = np.random.default_rng(19)
        for c in (rng.integers(0,10,(3,5)),np.zeros((3,5)),rng.random((3,5))):
            best = {}
            for plan in itertools.product(opts,repeat=3):
                n = sum(map(sum,plan))
                total = sum(cost[0] if not cut[0] else sum(v for v,x in zip(cost[1:],cut[1:]) if not x)
                            for cost,cut in zip(c,plan))
                # Equal totals prefer more splits at the first differing root, then earlier children.
                lex = tuple((-sum(t),*[-x for x in t]) for t in plan)
                best[n] = min(best.get(n,(np.inf,)),(total,lex,plan))
            for n in range(16):
                split,loss = tp.solve(c,n)
                self.assertAlmostEqual(loss,best[n][0])
                np.testing.assert_array_equal(split,best[n][2])

    def test_non_greedy(self):
        # Opening root 1 alone loses 1, but buys a 10-point child saving on the second split.
        split,loss = tp.solve([[5,0,0,0,0],[9,10,0,0,0]],2)
        self.assertEqual(loss,5)
        np.testing.assert_array_equal(split,[[0,0,0,0,0],[1,1,0,0,0]])

    def test_costs(self):
        p = pair()
        z,d = p.z.float().numpy(),np.asarray(p.wide)
        sse = tp._residuals(p.z)
        weights = tp._weights(d)
        for m in tp.COSTS:
            expected = np.empty((16,5))
            for i in range(16):
                y,x = divmod(i,4)
                for j in range(5):
                    v,u = divmod(j-1,2) if j else (0,0)
                    h = 2 if j else 4
                    g = [16*(4*y+2*v+a)+4*x+2*u+b for a in range(h) for b in range(h)]
                    e = ((z[g]-z[g].mean(0))**2).sum(1)
                    scalar = np.var(d[g])*len(g)
                    expected[i,j] = dict(z=e.sum(),d=scalar,
                                         joint=e.sum()/tp.Z_MEDIAN+scalar/tp.D_MEDIAN,
                                         guard=e@weights[g],shift=e@weights[np.asarray(g)^136])[m]
            np.testing.assert_allclose(tp.node_costs(m,d,sse),expected,rtol=3e-7)
        self.assertEqual(tp._median([0,3,4]),3.5)
        self.assertEqual(weights.max(),16.)
        np.testing.assert_array_equal(tp._weights(np.zeros(256)),np.ones(256))

    def test_slots(self):
        for p in (pair(),pair(True)):
            d = np.asarray(p.wide)
            for k,m in itertools.product(tp.BUDGETS,tp.COSTS):
                mean,peak = [tp.tree_slot(p,f"tree_{m}_{mode}",k) for mode in ("mean","peak")]
                self.assertEqual(mean["sources"],peak["sources"])
                groups = mean["sources"]
                self.assertEqual(sorted(itertools.chain.from_iterable(groups)),list(range(256)))
                self.assertTrue(all(len(g) in (1,4,16) and sorted(g)==g for g in groups))
                idx = mean["idx"].tolist()
                self.assertEqual(idx,sorted(set(idx)))
                self.assertEqual(idx,[max(g,key=d.__getitem__) for g in groups])
                self.assertEqual(idx,peak["idx"].tolist())
                self.assertEqual(len(mean["meta"]["split_nodes"]),(k-16)//3)
                expected = torch.stack([p.z[g].float().mean(0).bfloat16() for g in groups])
                self.assertTrue(torch.equal(mean["z"],expected))
                self.assertTrue(torch.equal(peak["z"],p.z[idx]))
                for slot in (mean,peak):
                    self.assertEqual(slot["z"].shape,(k,29))
                    self.assertEqual(slot["z"].dtype,p.z.dtype)
                    self.assertEqual(slot["meta"]["selected_wide"],d[idx].tolist())
                    json.dumps(slot["meta"],allow_nan=False)
                    add_evidence(p,slot,"map")
                    self.assertTrue(torch.equal(slot["extra"][:,0],torch.tensor(d[idx],dtype=torch.float32)))

    def test_k16_identity(self):
        p = pair()
        for name,control in (("mean","merge_anchor"),("peak","merge_peak")):
            ref = merge_slot(p,control,16)
            for cost in tp.COSTS:
                a = tp.tree_slot(p,f"tree_{cost}_{name}",16)
                self.assertEqual(a["sources"],ref["sources"])
                self.assertTrue(torch.equal(a["idx"],ref["idx"]))
                self.assertTrue(torch.equal(a["z"],ref["z"]))

    def test_invalid(self):
        p = pair()
        for name,k in (("tree_z_mean",36),("tree_bad_mean",64),("tree_z_peak",64.)):
            with self.assertRaises(ValueError):
                tp.tree_slot(p,name,k)
        with self.assertRaises(ValueError):
            tp.solve([[1]*5],6)
        with self.assertRaises(ValueError):
            tp.solve([[np.nan]*5],1)
        p.refs = (p.q,p.q)
        with self.assertRaises(ValueError):
            tp.tree_slot(p,"tree_z_mean",64)


if __name__=="__main__":
    unittest.main()
