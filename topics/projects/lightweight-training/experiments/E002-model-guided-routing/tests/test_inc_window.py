"""Small artificial tensors only. No image, model or trial data required."""
import unittest
import torch

from e002 import inc_window as w, inc_window_check as audit, inc_window_stats as stats
from e002.runlog import tensor_digest


class WindowTest(unittest.TestCase):
    def setUp(self):
        self.dev = torch.randn(len(w.TAPS),576,generator=torch.Generator().manual_seed(81))
        self.r = torch.randn(576,8,generator=torch.Generator().manual_seed(123)).bfloat16()
        self.q = self.r.flip(0)

    def test_geometry(self):
        for scores in (torch.zeros(576),torch.arange(576).float(),self.dev[w.TAPS.index(24)]):
            d = self.dev.clone()
            d[w.TAPS.index(24)] = scores
            cells,groups,idx = w.geometry(scores)
            other,anchors = audit.independent(d)
            self.assertEqual((cells["S"],cells["W"],idx),(other["S"],other["W"],anchors))
            self.assertEqual(len(groups),40)
            self.assertEqual(len(set(idx)),40)
            self.assertEqual(sorted(sum(groups,[])),sorted(set(range(576))-set(cells["S"]+cells["W"])))
            self.assertTrue(all(a in g for a,g in zip(idx,groups)))
            self.assertTrue(set(w.topk_stable(scores,8))<=set(cells["W"]))

    def test_integrity(self):
        data = w.routes(self.r,self.q,self.dev,w.arms("ad",w.P))
        cells,groups,idx = w.geometry(self.dev[w.TAPS.index(24)])
        rows = {}
        for a,(r,ri,v,vi,sel) in data.items():
            self.assertTrue(torch.equal(v,self.q[vi]))
            self.assertEqual(len(ri)+len(vi),88)
            if a in w.ARMS:
                for i,g in zip(idx,groups):
                    self.assertTrue(torch.equal(r[ri.tolist().index(i)],self.r[g].float().mean(0).bfloat16()))
                raw = r[[ri.tolist().index(i) for i in cells[a[0]]]]
                self.assertTrue(torch.equal(raw,self.r[cells[a[0]]].roll(7 if a.endswith("-roll") else 0,0)))
            sel.update(ref_pixels="p",query_z="q",ref_z="r",embeds_sha256=tensor_digest(torch.cat([r,v])),
                       pos_sha256=tensor_digest(audit.positions("qwen",ri.tolist(),vi.tolist(),30)))
            rows[a] = {"selection":sel}
        audit.verify_group(rows)
        rows["WW-roll"]["selection"]["canonical_sha"] = "broken"
        with self.assertRaises(ValueError):
            audit.verify_group(rows)

    def test_coincident(self):
        d = self.dev.clone()
        y,x = torch.arange(576)//24,torch.arange(576)%24
        d[w.TAPS.index(24)] = -(x*x+y*y)
        data = w.routes(self.r,self.q,d,w.ARMS)
        self.assertEqual(data["SS"][-1]["overlap"],24)
        self.assertTrue(torch.equal(data["SS"][0],data["WW"][0]))
        self.assertFalse(torch.equal(data["WW-roll"][0],data["WW"][0]))
        with self.assertRaises(ValueError):
            w.routes(torch.zeros_like(self.r),self.q,d,w.ARMS)

    def test_contrasts(self):
        r = {a:{k:dict(product=k,code=k,V_type=int((a=="SS" and k=="ZW") or
              (a=="WW" and k=="HS"))) for k in ("HS","ZW")} for a in w.ARMS}
        contrasts = {(d["contrast"],d["group"]):d["estimate"] for d in stats.contrasts(r,draws=20)}
        self.assertEqual(contrasts["diagonal","all"],.5)
        self.assertEqual(contrasts["SS_minus_roll","ZW minus HS"],1.)
        self.assertEqual(contrasts["WW_minus_roll","ZW minus HS"],-1.)
        self.assertEqual(stats.semantic({"scores":{"A":-2.,"B":-1.},"menu":{"B":"ZW","A":"HS"}}),1.)
