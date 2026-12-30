"""N8 / S6 CPU checks. No model, dataset, tokenizer or GPU required."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from e002 import inc_corner as corner
from e002.runlog import tensor_digest


def stream():
    for i,cell in enumerate(corner.CELLS):
        yield dict(cell=cell,donor=str(i),sha="px"+cell),torch.tensor(i)


def features(i):
    """Only corners differ at H7. Later taps move the twelve winning cells."""
    h = torch.zeros((576,4,2),dtype=torch.bfloat16)
    h[...,0] = 1
    z = torch.ones((576,2),dtype=torch.bfloat16)
    z[:,1] = i
    layer = h.clone()
    if i >= 0:
        h[list(corner.CORNERS),:,1] = i
        start = 120 + 24*i
        layer[start:start+12] = torch.tensor([1.,1.]) if i else torch.tensor([0.,1.])
    return dict(h7=h,h16=layer,h24=layer,z=z)


NATIVE = dict(selection=dict(query_cells=list(range(120,132)))),dict(line=21)


class CornerChecks(unittest.TestCase):
    def test_patches_and_donor_hash(self):
        self.assertEqual(corner.CELLS,("00","V","N","P"))
        expected = [24*y+x for y in range(24) for x in range(24)
                    if min(y,23-y) < 4 and min(x,23-x) < 4]
        self.assertEqual(list(corner.CORNERS),expected)
        base = torch.zeros((2304,1176),dtype=torch.bfloat16)
        donor = torch.arange(2304).bfloat16()[:,None].expand_as(base).contiguous()
        wanted = base.clone()
        for j in expected:
            wanted[4*j:4*j+4] = donor[4*j:4*j+4]
        cache = {"a":base,"b":donor}
        index = {("a",c):dict(view_id="a",cell=c,donor="a" if c=="00" else "b",
                             sha=tensor_digest(base if c=="00" else wanted)) for c in corner.CELLS}
        for row,px in corner.states(None,"a",index,cache):
            self.assertTrue(torch.equal(px,base if row["cell"]=="00" else wanted))
        self.assertFalse(base.any())
        index["a","N"]["sha"] = tensor_digest(base)
        with self.assertRaisesRegex(ValueError,"transplanted"):
            list(corner.states(None,"a",index,cache))
        with patch.object(corner.inc_hot,"load",return_value=(donor,None)):
            with self.assertRaisesRegex(ValueError,"original BF16"):
                corner.pixels(Path("b"),tensor_digest(base))

    def test_native_coordinate_and_gate_lock(self):
        def tower(px,grid,taps):
            self.assertEqual(grid.tolist(),[[1,48,48]])
            self.assertEqual(taps,(16,24) if px.item()==-1 else (7,16,24))
            return features(px.item())
        host = SimpleNamespace(device="cpu",features=Mock(side_effect=tower))
        ledger = Mock()
        ref = corner.reference(host,"qwen",torch.tensor(-1),ledger)
        rows = {(c,r):(inp,info) for r,c,inp,info in corner.layouts(host,"qwen",ref,stream(),NATIVE,ledger)}
        self.assertEqual(len(rows),16)
        self.assertEqual(host.features.call_count,5)
        for i,c in enumerate(corner.CELLS):
            (r,ri,v,vi,_),a = rows[c,"fixed28"]
            moving,b = rows[c,"all28"]
            self.assertEqual(vi.tolist(),list(range(120,132)))
            self.assertTrue(torch.equal(v,features(i)["z"][vi]))
            self.assertEqual(a["z_fixed"],a["row_hashes"][2])
            self.assertEqual(a["z_source"],NATIVE[1])
            self.assertEqual(a["g16"],1.)
            self.assertEqual(moving[3].tolist(),list(range(120+24*i,132+24*i)))
            self.assertEqual(len(r),16)
            self.assertTrue(torch.equal(ri,moving[1]))
            self.assertEqual(rows[c,"global"][1]["g16"],b["g16"])
            self.assertEqual(rows[c,"full"][1]["g16"],b["g16"])
            self.assertEqual(len(rows[c,"global"][0][3]),72)
            self.assertEqual(len(rows[c,"full"][0][3]),576)
            self.assertAlmostEqual(a["h7_l2"],float(i))
            self.assertAlmostEqual(a["z_l2"],float(i))
            self.assertAlmostEqual(a["h7_cos"],1-1/(1+i*i)**.5)
            self.assertAlmostEqual(a["z_cos"],a["h7_cos"])
            if i:
                self.assertNotEqual(a["g16"],b["g16"])

    def test_paired_ad_and_inner_guard(self):
        def pair(ref,px,taps):
            self.assertEqual(taps,(7,))
            self.assertEqual(ref.item(),-1)
            return dict(ref=features(-1),qry=features(px.item()))
        host = SimpleNamespace(device="cpu",pair=Mock(side_effect=pair))
        ledger = Mock()
        ref = corner.reference(host,"ad",torch.tensor(-1),ledger)
        for i,(r,c,inp,info) in enumerate(corner.layouts(host,"ad",ref,stream(),NATIVE,ledger)):
            self.assertEqual((r,c,info["comparison"],info["g16"]),("ad",corner.CELLS[i],"off",None))
            self.assertEqual((len(inp[0]),len(inp[2])),(576,576))
            self.assertEqual(info["z_fixed"],tensor_digest(features(i)["z"][120:132]))
            self.assertEqual(info["h7_corner"],tensor_digest(features(i)["h7"][list(corner.CORNERS)]))
        self.assertEqual(host.pair.call_count,4)
        bad = features(1)
        bad["h7"][corner.INNER[0],0,0] = 2
        host.pair.side_effect = [pair(torch.tensor(-1),torch.tensor(0),(7,)),dict(ref=features(-1),qry=bad)]
        with self.assertRaisesRegex(ValueError,"outside"):
            list(corner.layouts(host,"ad",ref,stream(),NATIVE,ledger))

    def test_reuse_order_and_resume(self):
        sel = dict(support="R2",support_view_id="ref",ref_anchors=[0],query_cells=[1],
                   row_hashes=["a","b","c","d"],template_sha256="t",pos_sha256="p",
                   embeds_sha256="e",comparison="absent")
        parent = dict(key=["core12.pool","r2","q"],selection=sel,answer=dict(decode_ok=True,steps=1))
        old = {("all28","q"):(parent,{"line":77})}
        history = {}
        def ask(route,cell,previous=None,**changes):
            return corner.answer(None,None,None,dict(sel,**changes),(route,cell,"q"),
                                 False,old,history,Mock(),previous)
        with patch.object(corner.inc_gain,"answer_record",
                          side_effect=lambda *a:dict(answer=parent["answer"],selection=a[3])) as gen:
            self.assertEqual(ask("all28","00")["reused_from"],parent["key"])
            self.assertEqual(ask("fixed28","00")["alias"],["all28","00","q"])
            self.assertEqual(ask("all28","V")["alias"],["all28","00","q"])
            alias = ask("fixed28","V")
            self.assertEqual(alias["reused_from"],["all28","V","q"])
            self.assertFalse(alias["replay"])
            self.assertIsNone(alias["parent"])
            del history["fixed28","V","q"]
            self.assertIs(ask("fixed28","V",previous=alias),alias)
            with self.assertRaisesRegex(ValueError,"resumed"):
                ask("fixed28","V",previous=dict(alias,seconds=1.))
            self.assertIsNone(ask("all28","N",embeds_sha256="other")["alias"])
            self.assertEqual(ask("fixed28","N")["alias"],["all28","00","q"])
            self.assertEqual(gen.call_count,1)
            with self.assertRaisesRegex(ValueError,"ambiguous"):
                ask("all28","P",row_hashes=[0]*4)


if __name__ == "__main__":
    unittest.main()
