"""G8 CPU tests. Synthetic features, no checkpoints or GPU calls."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from e002 import inc_reverse as rev, inc_reverse_check as audit
from e002.signals import local_deviation


def synthetic(n=576):
    # Disjoint high local forward and reverse cells, with a many-to-one reverse projection.
    f = torch.arange(n, 0, -1).float()
    b = torch.arange(n).float()
    layer = {"f_local":{"dev":f}, "b_local":{"dev":b, "match_cell":torch.arange(n)//2},
             "f_global":{"dev":f/2}, "b_global":{"dev":b/2}, "g":b/3}
    return {"h16":layer, "h24":layer}


class ReverseTests(unittest.TestCase):
    def test_matrix_and_both_directions(self):
        gen = torch.Generator().manual_seed(72)
        q, r = torch.randn((2, 12, 4, 9), generator=gen, dtype=torch.bfloat16)
        layer, _, _ = rev.compute(q, r, (3,4))
        rev.validate_layer(layer, (3,4))
        for tag, x, y in (("f",q,r), ("b",r,q)):
            for k,v in zip(("dev","match_cell","match_sub","distances"), local_deviation(x,y,(3,4))):
                rev.same(layer[tag+"_local"][k],v,k)
            # Independent loops for unrestricted matching of each of the four sub-blocks.
            all_y = torch.nn.functional.normalize(y.float().reshape(48,-1))
            for i in range(12):
                for j in range(4):
                    z = torch.nn.functional.normalize(x[i,j].float(),dim=0)
                    winner = (all_y @ z).argmax()
                    m = layer[tag+"_global"]
                    self.assertEqual(int(m["positions"][i,j]), int(winner))
                    self.assertAlmostEqual(float(m["distances"][i,j]), float(1-all_y[winner]@z), places=5)

    def test_local_worst_need_not_be_global_worst(self):
        # A remote perfect match for local sub-block 0 leaves sub-block 1 worst.
        sim = torch.zeros((12,12))
        sim[0,8], sim[1,0], sim[2:4,4] = 1., .5, .75
        local = rev.match(sim,rev.near_mask((1,3)))
        full = rev.match(sim)
        self.assertEqual(int(local["worst"][0]),0)
        self.assertEqual(int(full["worst"][0]),1)
        self.assertEqual(float(full["dev"][0]),.5)
        self.assertEqual(float(full["distances"][0,local["worst"][0]]),0.)
        self.assertEqual(int(local["positions"][0,0]),0)

    def test_bounds_and_corruption(self):
        x = torch.eye(4).repeat(6,1,1)
        layer,_,_ = rev.compute(x,x,(2,3))
        rev.validate_layer(layer,(2,3))
        self.assertEqual(int(layer["b_local"]["positions"][2,0]),4)
        layer["b_local"]["positions"][2,0] = 0
        with self.assertRaisesRegex(ValueError, "nonlocal"):
            rev.validate_layer(layer,(2,3))
        with self.assertRaisesRegex(ValueError,"bitwise"):
            rev.same(torch.tensor([0.]),torch.tensor([-0.]),"zero")

    def test_reverse_bounds_even_if_summaries_consistent(self):
        x = torch.eye(4).repeat(6,1,1)
        layer,_,_ = rev.compute(x,x,(2,3))
        for domain in ("local","global"):
            layer["b_"+domain]["distances"].fill_(.25)
            layer["b_"+domain]["dev"].fill_(.25)
        with self.assertRaisesRegex(ValueError,"transpose"):
            rev.validate_layer(layer,(2,3))

    def test_native_selection_and_projection(self):
        data = synthetic()
        self.assertEqual(rev.select(data,"local16","s"),list(range(24)))
        self.assertEqual(rev.select(data,"g24","s"),list(range(552,576)))
        self.assertEqual(rev.select(data,"reverse16","s"),list(range(12))+list(range(564,576)))
        self.assertEqual(rev.select(data,"project24","s"),list(range(12))+list(range(276,288)))
        ids,scores = rev.order(data,"project24","s")
        self.assertEqual(ids[12:14],[287,286])
        self.assertEqual(scores[12:14],[575,573])
        self.assertEqual(rev.select(data,"random16","s"),rev.select(data,"random24","s"))
        self.assertNotEqual(rev.select(data,"random16","s"),rev.select(data,"random16","t"))
        for mode in audit.ARMS:
            x = rev.select(data,mode,"s")
            self.assertEqual(x,sorted(set(x)))
            self.assertEqual(len(x),24)
        data["h16"]["b_local"]["match_cell"].zero_()
        with self.assertRaisesRegex(ValueError, "distinct"):
            rev.order(data,"project16","s")
        with self.assertRaisesRegex(ValueError, "unknown"):
            rev.order(data,"wrong24","s")

    def test_atomic_resume_and_conflict(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"output.pt"
            x = synthetic()
            first = rev.save_checked(p,x)
            original = p.read_bytes()
            self.assertEqual(first,rev.save_checked(p,x))
            bad = copy.deepcopy(x)
            bad["h24"]["g"][0] = 1.
            with self.assertRaisesRegex(ValueError,"conflicting"):
                rev.save_checked(p,bad)
            self.assertEqual(p.read_bytes(),original)
            self.assertEqual(list(Path(tmp).iterdir()),[p])

    def test_verification_checks_cached_scores(self):
        x = torch.eye(4).repeat(6,1,1)
        layer,pos,cos = rev.compute(x,x,(2,3))
        old = {k:layer["f_local"][k].repeat(8,1) for k in ("dev","match_cell","match_sub")}
        old.update(top5_cos=cos.repeat(8,1,1),top5_pos=pos.repeat(8,1,1))
        rev.verify_parent(layer,old,16,pos,cos)
        old["top5_cos"][rev.TAPS.index(16),0,2] = -.5
        with self.assertRaisesRegex(ValueError,"top5_cos"):
            rev.verify_parent(layer,old,16,pos,cos)
        old["dev"][rev.TAPS.index(24),0] = .01
        with self.assertRaisesRegex(ValueError,"dev"):
            rev.verify_parent(layer,old,24)

    def test_location_tie_and_blind_folds(self):
        self.assertEqual(audit.vote([575,0,12,288]),"lower-right")
        self.assertEqual(audit.vote([0,575,574,12]),"lower-right")
        rows = [dict(product=p, batch=b, support=s, arm=m, n=i+base+offset, v=i+base+offset+1)
                for i,p in enumerate(("a","b","c")) for b,base in (("one",0),("two",10))
                for s,offset in (("R1",0),("R2",100)) for m in ("local16","g16")]
        audit.calibrate(rows)
        self.assertEqual(rows[0]["t10"],2)
        self.assertEqual(rows[2]["t10"],102)
        self.assertEqual(rows[4]["t10"],12)
        self.assertEqual(rows[8]["hit10"],0)  # exact tie at the other categories' maximum
        self.assertEqual(rows[-1]["t10"],111)
        self.assertEqual(rows[-1]["fp10"],1)

    def test_paired_summaries_and_coverage_tradeoff(self):
        cases, items = {}, {}
        for i in (0,1):
            mask = np.zeros(576)
            mask[i] = 1.
            items[i] = dict(coverage=mask)
            for s in rev.SUPPORTS:
                for mode in ("local16","reverse16"):
                    cells = list(range(24)) if mode=="reverse16" else list(range(24,48))
                    cov = float(mask[cells].sum())
                    cases[i,s,mode] = dict(arm=mode, pair_id=i, support=s, V=i, N=-i, shift_v=i, n_cells=cells,
                                           v_cells=cells, product=str(i), code="QS", area="tiny", batch="one",
                                           n=0.,v=cov,n_local=0.,v_local=cov,coverage=cov,
                                           rank=int(cov>0), truth=None, location_rank1=None, core_coverage=0.,
                                           tail_coverage=cov,hit10=int(s=="R2"),fp10=int(s=="R1"),hit5=0,fp5=0)
        main, joint = audit.summarize(cases,items)
        filtered = [r for r in joint if r["group"]=="QS" and r["arm"]=="reverse16"]
        self.assertEqual(len(filtered),1)
        r = filtered[0]
        self.assertEqual((r["both_rescue"],r["both_hit10"],r["any_fp10"],r["location_n"]),(2,0,2,0))
        self.assertEqual(r["both_coverage"],1.)
        self.assertEqual({r["rescue"] for r in main if r["group"]=="all"},{0,2})


if __name__ == "__main__":
    unittest.main()
