"""CPU-only checks of N9 movement, cache keys, arm accounting and mask area."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from e002 import inc_shift as worker, inc_shift_check as check, inc_shift_input as prep
from e002.materialize import cell_coverage


def trial(d):
    rows = {}
    for cell,moves in prep.arms(d).items():
        rows[cell] = {k:dict(dx=x,dy=y,sha=f"{k}{x},{y}",rgb=f"{k}{x},{y}")
                      for k,(x,y) in zip("QR",moves)}
    return dict(view_id="q",support_id="r",support="R1",arms=rows,dx=d[0],dy=d[1],
                raw_dx=d[0],raw_dy=d[1],original=.5,proposed=.7,accepted=d!=(0,0),
                offgrid=d!=prep.arms(d)["grid14"][1])


class TestShift(unittest.TestCase):
    def test_moves_and_gate(self):
        original = {"q":dict(sha0="Q0,0",rgb="Q0,0"),"r":dict(sha0="R0,0",rgb="R0,0")}
        for d in ((0,0),(3,-5),(-7,21),(28,-28)):
            check.check_moves(trial(d),original)
        t = trial((7,-21))
        with self.assertRaises(ValueError):
            check.check_moves(dict(t,proposed=.4),original)
        t["arms"]["10"],t["arms"]["01"] = t["arms"]["01"],t["arms"]["10"]
        with self.assertRaises(ValueError):
            check.check_moves(t,original)

    def test_reference_cache_keeps_distinct_displacements(self):
        x = np.zeros((672,672,3),dtype=np.uint8)
        host = SimpleNamespace(device="cpu",features=lambda *args,**kw:dict(h16=px,h24=px,z=px))
        px = torch.ones((2304,1176),dtype=torch.bfloat16)
        proof = dict(dx=1,dy=0,sha=worker.tensor_digest(px),rgb=worker.original.tone.pixel_hash(x))
        cache, calls = {}, Counter()
        with patch.object(worker.images,"pixels",return_value=(px,torch.tensor([[1,48,48]]))):
            for d in (1,-1,1):
                worker.state(host,x,(d,0),dict(proof,dx=d),cache,SimpleNamespace(add=calls.update),"ref")
            self.assertEqual(calls["ref"],2)
            with self.assertRaises(ValueError):
                worker.state(host,x,(1,0),dict(proof,sha="wrong"),cache,None,"ref")
            with self.assertRaises(ValueError):
                worker.state(host,x,(-1,0),proof,cache,None,"ref")

    def test_distinct_geometries_and_original_reuse(self):
        index = torch.arange(576)
        z = index[:,None].float()
        fixed = {route:(z,index,z,index,None) for route in worker.ROUTES}
        for d,n in (((0,0),1), ((3,4),5), ((16,2),6)):
            t, calls = trial(d), Counter()
            with patch.object(worker.shift,"estimate",return_value={"dx":d[0],"dy":d[1]}), \
                 patch.object(worker,"state",return_value=(None,None)), \
                 patch.object(worker.inc_gain,"native_layouts",return_value=(fixed,0.,{})):
                rows = list(worker.layouts(None,None,None,t,{},SimpleNamespace(add=calls.update)))
            self.assertEqual(calls["matches"],n)
            self.assertEqual([(r,c) for r,c,*_ in rows],[(r,c) for c in check.CELLS for r in check.ROUTES])
            self.assertEqual(rows[2][-1]["ref_move"],list(d))
            self.assertEqual(rows[4][-1]["query_move"],[-x for x in d])

    def test_answer_alias_uses_earliest_full_input(self):
        selection = dict(support="R1",support_view_id="r",template_sha256="t",pos_sha256="p",
                         embeds_sha256="a",row_hashes=[1,2,3,4],query_cells=[1],ref_anchors=[2],
                         comparison="absent")
        parent = dict(key=["full.full","base","q"],selection=selection,answer={"decode_ok":True},scores={},
                      margin=0.,input={})
        loc, done, calls = dict(line=1), {}, Counter()
        old = {("full","q"):(parent,loc)}
        previous = {}
        for cell in check.CELLS:
            key = ("full",cell,"q")
            record = worker.inc_gain.answer(None,None,None,selection,key,False,old,done,SimpleNamespace(add=calls.update))
            record.update(model="qwen",key=list(key))
            origin = check.gain.check_origin(record,parent,loc,previous,False)
            self.assertEqual(origin,"reused" if cell=="00" else "aliases")
            previous[cell] = record
        self.assertEqual(calls["reused"],6)
        bad = dict(record,selection=dict(selection,embeds_sha256="b"))
        with self.assertRaises(ValueError):
            check.gain.check_origin(bad,parent,loc,{"00":previous["00"]},False)

    def test_mask_area_and_reflected_border(self):
        mask = np.zeros((1024,1024),dtype=bool)
        mask[30:123,1:104] = True
        x = check.mask_mass(mask,0,0)
        np.testing.assert_array_equal(np.round(x*mask.sum()*576/1024**2,6).reshape(24,24),cell_coverage(mask))
        shifted = check.mask_mass(mask,28,0).reshape(24,24)
        np.testing.assert_array_equal(shifted[:,1:],x.reshape(24,24)[:,:-1])
        self.assertEqual(shifted[:,0].sum(),0)
        mask.fill(False)
        mask[0,0] = True
        self.assertEqual(check.mask_mass(mask,-1,0).sum(),0)
        mask.fill(True)
        self.assertAlmostEqual(check.mask_mass(mask,15,-20).sum(),(672-15)*(672-20)/672**2)
