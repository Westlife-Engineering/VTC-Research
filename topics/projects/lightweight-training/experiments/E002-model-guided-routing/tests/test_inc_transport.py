"""M4 CPU tests. All tensors are synthetic and no checkpoint is opened."""
import unittest

import torch

from e002.inc_equalpatch_check import geometry, positions
from e002.inc_transport import (CLAMP,CROSS,EDITS,edit,intersection,keys,layouts,
                                restrict,rows,tensor_digest)
from e002.inc_transport_check import cross,effects,specification,summarize


class TestTransport(unittest.TestCase):
    def test_intersection(self):
        selected = list(range(0,576,24))
        self.assertEqual(intersection([0,1,24,551,552,575],selected),[0,24,552])
        for bad in ([1,1],[5,4],[576],[-1]):
            with self.assertRaises(ValueError):
                intersection(bad,selected)
        with self.assertRaises(ValueError):
            intersection([],selected[:-1])
        self.assertEqual(len(keys("ad","pid",[])),10)
        self.assertEqual(len(keys("qwen","pid",[1])),40)
        self.assertEqual(len(keys("ad","pid",[1])),50)

    def test_physical_slice(self):
        data = torch.randn((3,4,16),generator=torch.Generator().manual_seed(8)).bfloat16()
        cells = [0,11,120,575]
        selected = [11,575]
        actual,_ = geometry(data,"pid","N",cells)
        parent = {k:dict(selection=dict(cell_sha=[tensor_digest(x) for x in v])) for k,v in actual.items()}
        edits,doses = restrict(data,"pid","N",cells,selected,parent)
        base = torch.zeros(576,16,dtype=torch.bfloat16)
        base[cells] = data[0]
        for a in EDITS:
            result,changed = edit(base,selected,edits,a)
            self.assertEqual(changed,[] if a=="base" else selected)
            self.assertTrue(torch.equal(result[selected],actual[a][[1,3]]))
            self.assertTrue(torch.equal(result[[0,120]],base[[0,120]]))
            self.assertEqual(len(doses[a]["delta_rms"]),2)
        with self.assertRaises(ValueError):
            edit(base,[0,11],edits,"target")
        with self.assertRaises(ValueError):
            restrict(data,"pid","N",cells,[0,120,576],parent)
        parent["angle_target"]["selection"]["cell_sha"][0] = "bad"
        with self.assertRaises(ValueError):
            restrict(data,"pid","N",cells,selected,parent)

    def test_layouts(self):
        ref = torch.arange(576).view(-1,1).float()
        z = ref+1000
        cmp = torch.arange(100).view(-1,1).float()+2000
        selected = list(range(23,576,24))
        for m in ("qwen","ad"):
            for layout in layouts(m):
                ri,qi,pos,spec = specification(m,layout,selected)
                r,i,x,j,_ = rows(ref,z,cmp,selected,layout)
                self.assertEqual(i.tolist(),ri)
                self.assertEqual(j.tolist(),qi)
                self.assertEqual(len(r)+len(x)+56,spec["length"])
                self.assertEqual(pos.shape[-1],spec["length"])
                self.assertEqual(int(pos.max())+1,256 if m=="ad" else 104)
                if layout==CLAMP:
                    self.assertTrue(torch.equal(x[-100:],cmp) and torch.equal(r[-100:],cmp))
                    self.assertTrue(torch.equal(pos,positions("ad")))
                else:
                    self.assertTrue(torch.equal(x,z[j]))
                    self.assertTrue(torch.equal(r,ref[i]+(25 if len(i)==64 else 0)))
                    if len(j)==24:
                        self.assertEqual(spec["query_index"],[k+(693 if m=="ad" else 593) for k in selected])

    def test_cross_signs(self):
        m = {"N":dict(target=2,sibling=1,angle_target=2,angle_sibling=2),
             "V":dict(target=-1,sibling=2,angle_target=2,angle_sibling=2)}
        effect = effects(m)
        self.assertEqual(effect["natural"],dict(insert=1,remove=3,local=2,common=-1))
        self.assertEqual(effect["angle"]["local"],0)
        contrasts = cross(dict(zip(CROSS,[2,4,8,1]))|{CLAMP:0})
        self.assertEqual(contrasts["short_Q_at64"],-2)
        self.assertEqual(contrasts["short_Q_at576"],7)
        self.assertEqual(contrasts["interaction"],9)
        self.assertEqual(contrasts["add_comparison"],-1)

    def test_empty_is_missing(self):
        blank = dict(cells=[9],common=[],baseline={"D":{"x":1},"C":{"x":2}})
        out = summarize([blank],"qwen")
        self.assertEqual(out["no_intersection"],1)
        self.assertEqual(out["no_m3"],0)
        self.assertEqual(out["eligible"],0)
        self.assertEqual(out["baseline"]["D"]["x"]["mean"],1)
        self.assertEqual(out["contrasts"]["natural"]["insert"],{})
