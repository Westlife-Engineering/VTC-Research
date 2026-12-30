"""Adversarial CPU checks for N7. Synthetic rows only."""
import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from e002 import inc_gain_check as check
from e002.config import EOS, NO, YES
from e002.runlog import tensor_digest


class GainChecks(unittest.TestCase):
    def test_consensus_and_global(self):
        d = [0.5] * 576
        # H16 gives one late cell a lead. H24 suppresses it. Ties prefer raster order.
        d[-1] = 1.
        cos = np.ones(576)
        cos[:4] = [0.5,0.75,0.875,0.9375]
        geom = dict(dev16=d,dev24=[1.]*575+[0.],cos16=cos)
        cells,g = check.geometry(geom)
        self.assertEqual(cells["all28"],list(range(12)))
        self.assertEqual(cells["global"],[*range(71),575])
        self.assertEqual(cells["full"],list(range(576)))
        self.assertEqual(g,0.9375/4)
        for bad in (dict(dev16=d[:-1]),dict(dev24=[math.nan]*576),dict(cos16=[0.]*576)):
            with self.assertRaises(ValueError):
                check.geometry({**geom,**bad})

    def test_contrast_bits_and_crossed_support(self):
        pixels = dict(q=dict(sha0="q0",sha1="q1"),r=dict(sha0="r0",sha1="r1"))
        index = tensor_digest(torch.arange(576))
        sel = dict(query_pixels="q1",ref_pixels="r0",query_features={"z":"a"*64},
                   ref_features={"z":"b"*64},query_cells=check.ALL,ref_anchors=check.ALL,
                   row_hashes=["b"*64,index,"a"*64,index],embeds_sha256="c"*64)
        bank = {}
        check.physical(sel,"ad","10","q","r",pixels,bank)
        with self.assertRaises(ValueError):
            check.physical(sel,"ad","01","q","r",pixels,bank)
        for bad in (dict(query_features={"z":"d"*64},row_hashes=["b"*64,index,"d"*64,index]),
                    dict(row_hashes=["a"*64,index,"b"*64,index]),
                    dict(row_hashes=["b"*64,index,"a"*64,"a"*64])):
            with self.assertRaises(ValueError):
                check.physical({**sel,**bad},"ad","10","q","r",pixels,bank)

    def test_no_reuse_by_answer_or_cell_list(self):
        sel = dict(row_hashes=[1,2,3,4],query_cells=[1],ref_anchors=[2],
                   pos_sha256="p",template_sha256="t",embeds_sha256="e",support="R1",support_view_id="r")
        parent = dict(selection=sel,key=["core12.pool","base","q"],answer={},margin=0.,input={},scores={})
        loc = {"line":1}
        replay = dict(parent,model="qwen",key=["all28","00","q"],seconds=1.,variant="00",
                      parent=loc,alias=None,replay=True)
        self.assertEqual(check.check_origin(replay,parent,loc,{},True),"replays")
        reuse = dict(replay,seconds=0.,replay=False,reused_from=parent["key"])
        self.assertEqual(check.check_origin(reuse,parent,loc,{},False),"reused")
        for bad in (dict(margin=1),dict(parent=None),dict(reused_from=["not-the-parent"]),
                    dict(selection=dict(sel,row_hashes=[0,2,3,4]))):
            with self.assertRaises(ValueError):
                check.check_origin({**reuse,**bad},parent,loc,{},False)
        alias = dict(reuse,parent=None,alias="00",variant="10",reused_from=replay["key"])
        self.assertEqual(check.check_origin(alias,parent,loc,{"00":replay},True),"aliases")
        for bad in (dict(embeds_sha256="other"),dict(pos_sha256="other"),dict(row_hashes=[1,2,9,4])):
            with self.assertRaises(ValueError):
                check.check_origin(dict(alias,selection=dict(sel,**bad)),parent,loc,{"00":replay},True)

    def test_binary_tie_and_trailing_period(self):
        q = dict(pair_id="p",view_id="v",role="visible",product="x",camera="C1",kind="binary",
                 truth_letter="Yes",truth_semantic="Yes",area_bin="tiny",menu={},body="?",max_new_tokens=4)
        a = dict(ids=[YES,13,EOS[0]],text="Yes.",steps=3,first_token=YES,library_token=NO,
                 decode_ok=True,decode_first=42,stop="eos",bf16_tie=True,first_in_candidates=True,
                 top=[[YES,NO,2,3,4],[10.,10.,4.,2.,1.]])
        scores = {"Yes":math.log(.6),"No":math.log(.4)}
        z = dict(q,variant="10",question_id="v::binary",status="passed",body_sha256=check.sha(b"?"),
                 scores=scores,answer=a,selection={"endpoint":41},margin=scores["Yes"]-scores["No"])
        lm = SimpleNamespace(tok=SimpleNamespace(decode=lambda ids,skip_special_tokens:"Yes."))
        result = check.decode(z,q,lm)
        self.assertEqual((result["strict"],result["period"],result["pred"],result["library"]),(None,"Yes","Yes","No"))
        self.assertEqual((result["yes"],result["invalid"],result["tie"],result["changed_tie"]),(1,0,1,1))
        for bad in (dict(bf16_tie=False),dict(library_token=YES),dict(stop="limit"),
                    dict(top=[[YES,NO,2,3,4],[10.,9.,8.,7.,6.]])):
            with self.assertRaises(ValueError):
                check.decode(dict(z,answer=dict(a,**bad)),q,lm)
