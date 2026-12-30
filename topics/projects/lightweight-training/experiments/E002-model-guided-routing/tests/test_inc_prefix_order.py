"""CPU-only K6/O2 ordering, lineage, exact touch strata and decision tests."""
import copy
from dataclasses import replace
from itertools import combinations
import unittest
from unittest.mock import Mock, patch

import torch

from e002 import inc_prefix_order as w, inc_prefix_order_check as check, inc_prefix_order_stats as stats
from e002.lm import Packed


def design():
    rank = [(31*i+177)%576 for i in range(24)]
    halves = {}
    for s,changed in (("near",()),("hash",(2,3,9)),("far",(1,2,6,10))):
        for i in (0,1):
            halves[s+str(i)] = sorted(rank[2*j+(i^(j in changed))] for j in range(12))
    return rank,halves,w.orders(rank,halves)


def source():
    q = {k:k for k in w.k1.IDENTITY}
    q.update(body="a type question",question_id="x::type",truth_letter="A")
    sel = dict(query_cells=list(range(24)),pos_sha256="pos",embeds_sha256="embeds")
    r = {k:q[k] for k in w.k1.IDENTITY}
    r.update(asked_id=q["question_id"],body_sha256=w.body_hash(q),variant="base",support="R1",
             selection=sel,input={"rows_query":24},answer={"decode_ok":True,"steps":2,"ids":[32,14]},
             margin=.1,scores={"A":.2,"B":.1},seconds=1.)
    return q,sel,r


class PrefixOrder(unittest.TestCase):
    def test_independent_reconstruction_and_nonadditive_boundary(self):
        rank,halves,d = design()
        w.verify_orders(d,rank,halves)
        self.assertEqual(check.reconstruct(rank,halves),d)
        # Fixed row x slot and directed pair contributions must cancel exactly.
        def additive(seq):
            return sum((x+1)*(i+1)**2 for i,x in enumerate(seq))+sum(x*y*y for x,y in combinations(seq,2))
        totals = [additive(d[s+"0"])+additive(d[s+"1"]) for s in w.SCHEMES]
        self.assertEqual(len(set(totals)),1)
        # A term depending on separation need not cancel.
        self.assertNotEqual(abs(d["near0"].index(rank[0])-d["near0"].index(rank[2])),
                            abs(d["far0"].index(rank[0])-d["far0"].index(rank[2])))

    def test_reject_changed_ranks_membership_or_orientation(self):
        rank,halves,d = design()
        with self.assertRaises(ValueError):
            w.orders([rank[0]]*24,halves)
        broken = dict(halves,near0=sorted(rank[:12]),near1=sorted(rank[12:]))
        for method in (w.orders,check.reconstruct):
            with self.assertRaises(ValueError):
                method(rank,broken)
        for bad in (dict(d,near1=d["near0"]),dict(d,near0=d["near1"],near1=d["near0"]),
                    dict(d,reverse=d["SS"]),dict(d,near0=d["near0"][::-1])):
            with self.assertRaises(ValueError):
                w.verify_orders(bad,rank,halves)

    def test_exact_touch_including_reversal_and_equal_mass_counterexample(self):
        rank,_,d = design()
        # Flips at rank pairs 1,2,6,10. A mixed set cannot match even if
        # each first half contains the same amount of annotated area.
        for ix,expect in [((),0),((0,6),1),((2,5),-1),((0,2),0),((0,1,2,3),0)]:
            hit = {rank[i] for i in ix}
            self.assertEqual(w.matched(d,hit,"far"),expect)
            self.assertEqual(check.stratum(d,hit,"far"),expect)

    def test_embeddings_indices_and_positions_move_together(self):
        _,_,d = design()
        original = d["SS"]
        qry = torch.arange(576*4).view(576,4).bfloat16()
        slots = torch.arange(81,105)
        for ad in (True,False):
            anchors = [i*72+j*3 for i in range(8) for j in range(8)]
            pos = check.j4.positions(anchors,original,97,ad)
            emb = torch.arange(pos.shape[-1]*4).view(1,-1,4).bfloat16()
            emb[0,slots] = qry[original]
            offset = 17 + (676 if ad else 576)
            idx = [torch.tensor(anchors)+15,torch.tensor(original)+offset]
            base = Packed(emb,pos,torch.arange(15,79),slots,None,None,None,idx,None,None)
            meta = dict(query_cells=original,row_hashes=["ref","anchors","q","cells"])
            for cells in d.values():
                pack,s = w.permute(base,meta,cells,qry)
                self.assertTrue(torch.equal(pack.pos,check.j4.positions(anchors,cells,97,ad)))
                self.assertTrue(torch.equal(pack.embeds[0,slots],qry[cells]))
                self.assertTrue(torch.equal(pack.embeds[:,:81],base.embeds[:,:81]))
                self.assertTrue(torch.equal(pack.embeds[:,105:],base.embeds[:,105:]))
                self.assertEqual(pack.index[1].tolist(),[offset+x for x in cells])
                self.assertEqual(s["row_hashes"][2],w.tensor_digest(qry[cells]))
                self.assertEqual(s["pos_sha256"],w.tensor_digest(pack.pos))
            with self.assertRaises(ValueError):
                w.permute(base,meta,original,-qry)
            with self.assertRaises(ValueError):
                w.permute(replace(base,index=[idx[0],idx[1].flip(0)]),meta,original,qry)
            with self.assertRaises(ValueError):
                w.permute(base,meta,[original[0]]*24,qry)

    def test_replay_and_external_reuse(self):
        q,sel,fresh = source()
        key = "SS","base",q["question_id"]
        prev = dict(fresh,key=list(key))
        link = {"line":17,"key":list(key)}
        ledger = Mock()
        with patch.object(w,"answer_record",return_value=fresh) as call:
            replay = w.record(None,None,q,sel,key,"qwen",prev,link,True,ledger)
            reuse = w.record(None,None,q,sel,key,"qwen",prev,link,False,ledger)
            call.assert_called_once()
        self.assertEqual(check.gcheck.ancestry(replay,prev,link,True),"replays")
        self.assertEqual(check.gcheck.ancestry(reuse,prev,link,False),"short")
        bad = copy.deepcopy(fresh)
        bad["answer"]["ids"][-1] += 1
        with patch.object(w,"answer_record",return_value=bad),self.assertRaises(ValueError):
            w.record(None,None,q,sel,key,"qwen",prev,link,True,ledger)
        reuse["parent"] = None
        with self.assertRaises(ValueError):
            check.gcheck.ancestry(reuse,prev,link,False)

    def test_alias_rejects_changed_menu_positions_or_packed_values(self):
        q,sel,fresh = source()
        key = "hash0","base",q["question_id"]
        prev = dict(fresh,arm="near0",key=["near0",*key[1:]])
        seen = {tuple(sel["query_cells"]):prev}
        self.assertEqual(w.prior(key,q,sel,{},seen),(prev,None))
        for bad in (dict(sel,embeds_sha256="different"),dict(sel,pos_sha256="moved")):
            with self.assertRaises(ValueError):
                w.prior(key,q,bad,{},seen)
        with self.assertRaises(ValueError):
            w.prior(("hash0","shift",key[-1]),q,sel,{},seen)
        with self.assertRaises(ValueError):
            w.prior(key,dict(q,body="changed"),sel,{},seen)

    def test_two_percentage_points_need_eight_cases_and_no_normal_loss(self):
        def passed(dv,dr,dn):
            main = []
            for a in ("near0","SS","hash0"):
                for side in ("V","N"):
                    diff = dv if side=="V" else dn
                    main.append(dict(arm=a,model="qwen",menu="joint",role=side,n=360,
                            correct=90+diff*(a=="near0"),rank1=120+dr*(a=="near0")))
            return all(x["passed"] for x in stats.decision(main))
        self.assertTrue(passed(8,8,0))
        self.assertFalse(passed(7,8,0))
        self.assertFalse(passed(8,7,0))
        self.assertFalse(passed(8,8,-1))


if __name__=="__main__":
    unittest.main()
