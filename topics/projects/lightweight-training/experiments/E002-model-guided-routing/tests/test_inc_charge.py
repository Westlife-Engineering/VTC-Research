"""Synthetic row identity tests for independent comparison and raw sources."""
import copy
import unittest

import torch

from e002 import inc_charge as ch,inc_charge_check as ck


class FakeHost:
    def pair(self, ref, qry, taps=()):
        a,b=ref.item(),qry.item()
        def grid(x):
            return torch.full((576,3584),x,dtype=torch.bfloat16)
        def comp(x):
            return torch.full((100,3584),x,dtype=torch.bfloat16)
        return dict(ref=dict(z=grid(a)),qry=dict(z=grid(b)),cmp_ref=comp(a+10),cmp_qry=comp(a+b+30))


class FakeLedger:
    counts=0
    def add(self,paired_tower):
        self.counts+=paired_tower


class ChargeTest(unittest.TestCase):
    def observed(self):
        ledger=FakeLedger()
        refs=[(str(v),torch.tensor(v),None) for v in (3,5)]
        query=("7",torch.tensor(7),None)
        rows=list(ch.combinations(FakeHost(),"ad",refs,query,ledger))
        self.assertEqual([(k,c) for k,c,_,_ in rows],ck.SPECS["ad"])
        self.assertEqual(ledger.counts,2)
        out={}
        for k,c,(r,ri,q,qi,shape),sel in rows:
            a,b=(refs[int(i)][1].item() for i in c)
            self.assertEqual(r.shape,q.shape)
            self.assertTrue(torch.equal(ri,qi))
            self.assertTrue(torch.equal(ri,torch.arange(676 if k=="paired" else 576)))
            self.assertTrue((q[:576]==7).all() and (r[:576]==a).all())
            if k=="paired":
                self.assertTrue((q[576:]==37+b).all() and (r[576:]==10+b).all())
            sel.update(shape,template_sha256="a",pos_sha256="b",endpoint=308,query_view_id="7",
                       support_view_id=str(a),comparison_view_id=str(b) if k=="paired" else None,
                       embeds_sha256=k+c)
            out[k,c]=sel
        return out

    def test_sources(self):
        ck.join_cross(self.observed())

    def test_reject_wrong_pair_or_splice(self):
        sel=self.observed()
        for field in ("raw_hashes","comparison_hashes","row_hashes","template_sha256","comparison_pixels"):
            trial={k:copy.deepcopy(v) for k,v in sel.items()}
            arm=trial["paired","01"]
            if isinstance(arm[field],list):
                arm[field][0]="!"
            else:
                arm[field]="!"
            with self.subTest(field=field),self.assertRaises((AssertionError,ValueError)):
                ck.join_cross(trial)

    def test_deletion_must_match_its_endpoint(self):
        sel=self.observed()
        sel["ad","00"]["query_pixels"]="bad"
        with self.assertRaises((AssertionError,ValueError)):
            ck.join_cross(sel)

    def test_reject_equal_first_image(self):
        refs=[("3",torch.tensor(3),None)]*2
        with self.assertRaises((AssertionError,ValueError)):
            list(ch.combinations(FakeHost(),"ad",refs,("7",torch.tensor(7),None),FakeLedger()))
