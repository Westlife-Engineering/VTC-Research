"""K3 CPU-only routing, replay, lineage and duplicate-input contracts."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from e002 import inc_group as w, inc_group_check as check


def synthetic():
    q = {k:k for k in w.k1.IDENTITY}
    q.update(body="same menu",question_id="v::type",truth_letter="A")
    sel = dict(row_hashes=["r","i","z","j"],ref_anchors=list(range(64)),query_cells=list(range(12)),
               support="R1",support_view_id="ref",template_sha256="t",pos_sha256="p")
    prev = {k:q[k] for k in w.k1.IDENTITY}
    prev.update(asked_id=q["question_id"],body_sha256=w.body_hash(q),variant="base",support="R1",
                key=["core12.avg64","base",q["question_id"]],selection=dict(sel,source_hash="cache"),
                input={"rows_query":12},answer={"decode_ok":True,"steps":2,"ids":[33,14]},
                margin=.1,scores={"A":.2,"B":.1})
    return q,sel,prev


class Group(unittest.TestCase):
    def test_unmodified_rows_and_raster_order(self):
        ref = torch.arange(576*2).reshape(576,2).bfloat16()
        qry = -ref
        ss = w.j8.routes(ref,qry,list(range(24)))["SS"]
        cells = list(range(0,576,48))
        r,ri,z,zi,s = w.subset(ss,qry,cells)
        self.assertIs(r,ss[0])
        self.assertIs(ri,ss[1])
        self.assertEqual(ri.tolist(),[72*i+3*j for i in range(8) for j in range(8)])
        self.assertEqual(zi.tolist(),cells)
        self.assertTrue(torch.equal(z,qry[cells]))
        self.assertEqual(s,dict(ref_anchors=ri.tolist(),query_cells=cells))

    def test_h24_consensus_and_complements(self):
        x = dict(dev=torch.ones(len(w.TAPS),576))
        a = dict(order=list(range(24)),cells=list(range(24)),dev=[1.]*576)
        routes = {arm:list(range(12,24)) if arm.endswith("1") else list(range(12)) for arm in w.ARMS}
        w.check_routes(x,a,routes)
        for key,value in (("core",list(range(1,13))),("top",list(range(12,24))),
                          ("far1",list(range(12))),("near0",[0]*12),("hash0",list(reversed(range(12))))):
            with self.subTest(key=key),self.assertRaises(ValueError):
                w.check_routes(x,a,{**routes,key:value})
        with self.assertRaises(ValueError):
            w.check_routes(x,dict(a,order=list(reversed(range(24)))),routes)

    def test_short_only_for_matching_menu_and_physical_input(self):
        q,sel,prev = synthetic()
        link = {"line":3}
        short = {q["question_id"]:(prev,link)}
        def prior(menu="base",question=q,s=sel):
            return w.prior("core",menu,question,s,"cache",short,{})
        self.assertEqual(prior(),(prev,link))
        self.assertEqual(prior("shift"),(None,None))
        self.assertEqual(prior(question=dict(q,body="new menu")),(None,None))
        for k in sel:
            with self.subTest(k=k), self.assertRaises(ValueError):
                prior(s={**sel,k:"changed"})
        with self.assertRaises(ValueError):
            prior(question=dict(q,truth_letter="B"))

    def test_duplicate_arm_uses_first_identical_input_only(self):
        q,sel,prev = synthetic()
        prev.update(arm="near0",selection=sel,key=["near0","base",q["question_id"]])
        seen = {tuple(sel["query_cells"]):prev}
        key = ("hash0","base",q["question_id"])
        parent,link = w.prior(key[0],key[1],q,sel,"cache",{},seen)
        ledger = Mock()
        with patch.object(w,"answer_record",side_effect=AssertionError):
            row = w.record(None,None,q,sel,key,"ad",parent,link,ledger)
        ledger.add.assert_called_once_with(reused=1)
        self.assertEqual(check.ancestry(row,prev,None,False),"alias")
        with self.assertRaises(ValueError):
            w.prior(key[0],"shift",q,sel,"cache",{},seen)
        with self.assertRaises(ValueError):
            w.prior(key[0],"base",q,dict(sel,pos_sha256="new"),"cache",{},seen)
        row["reused_from"] = ["far0","base",key[2]]
        with self.assertRaises(ValueError):
            check.ancestry(row,prev,None,False)

    def test_replay_validates_decode_tail_not_just_first_token(self):
        q,sel,prev = synthetic()
        prev["selection"] = sel
        key = ("SS","base",q["question_id"])
        bad = copy.deepcopy(prev)
        bad["answer"]["ids"][-1] += 1
        with patch.object(w,"answer_record",return_value=bad),self.assertRaises(ValueError):
            w.record(None,None,q,sel,key,"ad",prev,{},Mock())

    def test_complete_shard_order(self):
        sample = SimpleNamespace(sides=lambda p:[(s,dict(view_id=p+s)) for s in ("N","V")])
        keys = w.keys(sample,["0","1"])
        self.assertEqual(len(keys),len(set(keys)))
        self.assertEqual(len(keys),68)
        self.assertEqual([k for k in keys if k[0]=="SS"],
                         [("SS",m,"0"+s+"::type") for s in ("N","V") for m in w.MENUS])
        self.assertEqual(keys[1:9],[(a,"base","0N::type") for a in w.ARMS])


if __name__=="__main__":
    unittest.main()
