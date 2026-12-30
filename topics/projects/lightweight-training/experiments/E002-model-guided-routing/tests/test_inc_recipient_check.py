"""Small assembly checks for C1. No checkpoint or images."""
from collections import Counter
import copy
import unittest
from unittest.mock import patch

import torch

from e002 import inc_recipient as run, inc_recipient_check as check
from e002.runlog import tensor_digest


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        cells = list(range(384))
        self.trial = dict(readable=cells)
        self.q = dict(view_id="v",question_id="v::binary")
        self.entry = dict(ref="normal",ref_z_sha="a"*64)
        self.regions = {}
        self.older = {}
        self.key = ("qwen","R1","v")
        for number,g in enumerate(run.REGIONS):
            links = {}
            original = None
            for a in run.ARMS:
                suffix = str(1+number*2+int(a!="x"))*64
                cells_hash = tensor_digest(torch.tensor(cells))
                rows = ["a"*64,tensor_digest(torch.arange(576)),suffix,cells_hash]
                sel = dict(support="R1",support_view_id="normal",row_hashes=rows,
                           template_sha256="b"*64,pos_sha256="c"*64,endpoint=32,embeds_sha256=suffix)
                if a in ("r","x"):
                    old = dict(input={},selection=dict(sel,query_cells=cells,ref_anchors=list(range(576))))
                    self.older[self.key,"u",check.targets(g)[a]] = old
                    original = [g,a,self.q["question_id"]]
                    links[a] = dict(selection=sel,origin="reuse",alias=None)
                else:
                    links[a] = dict(selection=sel,origin="alias",alias=original)
            self.regions[g] = dict(links=links,witness=dict(columns=3584))

    def read(self):
        def validate(trace,cells,x,y):
            return {a:dict(sha=y) for a in run.ARMS[1:]}
        count = Counter()
        with patch.object(check.iso,"packet",return_value=({},"b"*64,"c"*64,32)), \
             patch.object(run.op,"validate",validate), patch.object(check.gain,"decode",return_value={}), \
             patch.object(run.b8,"KEEP",("input",)):
            result = list(check.check_rows(self.q,"qwen","R1",self.entry,self.trial,
                          dict(regions=self.regions),None,self.older,False,iter([]),"",count))
        return result,count

    def test_only_identical_input_can_alias(self):
        self.assertEqual(self.read()[1],Counter(reuse=4,alias=12))
        self.regions["p"]["links"]["h"]["alias"][0]="t"
        with self.assertRaises(ValueError):
            self.read()

    def test_anchor_and_embedding_changes_rejected(self):
        orig = copy.deepcopy(self.regions)
        for k in ("embeds_sha256","pos_sha256","template_sha256","support_view_id"):
            self.regions=copy.deepcopy(orig)
            self.regions["t"]["links"]["f"]["selection"][k]="e"*64
            with self.assertRaises(ValueError):
                self.read()

    def test_endpoint_disagrees(self):
        self.older[self.key,"u","rt"]["selection"]["row_hashes"] = ["0"*64]*4
        with self.assertRaises(ValueError):
            self.read()

    def test_audit_columns(self):
        self.regions["p"]["witness"]["columns"]=2
        with self.assertRaises(ValueError):
            self.read()

    def test_identical_realized_geometry(self):
        self.assertEqual(check.targets("t"),{"x":"t","r":"rt"})
        self.assertEqual(check.targets("p"),{"x":"p","r":"rp"})
        z=dict(model="ad",support="R1",region="t",arm="r",role="N",angle_mean=.25,l2_mean=1.,
               rel_l2_mean=.5,tangent_cos_mean=1.,changed_fraction=1.,norm_error_max=0.,angle_error_max=0.)
        with self.assertRaises(ValueError):
            list(check.summarize([z]*350))
        actual,=list(check.summarize([z]*351))
        self.assertEqual([actual[k] for k in ("n","angle_mean_max","tangent_cos_mean_min")],[351,.25,1.])
