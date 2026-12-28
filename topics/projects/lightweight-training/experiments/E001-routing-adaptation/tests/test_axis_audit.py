from collections import defaultdict
import unittest

import numpy as np
import torch

from lt import axis_audit as audit
from lt.spatial_intervention import transform


class AxisAudit(unittest.TestCase):
    def test_transform_real_packed(self):
        for k in (16,64):
            idx = np.sort(np.random.default_rng(4).choice(256,k,replace=False))
            ref = np.arange(16)*4
            seq = ([5,13],19)
            parts = []
            for i in range(19):
                add = i+15*sum(v<i for v in seq[0])
                if i in (5,13):
                    ids = ref if i==5 else idx
                    parts.extend([[add,add+v//16,add+v%16] for v in ids])
                else:
                    parts.append([add]*3)
            pos = torch.tensor(parts,dtype=torch.long).T
            t = torch.arange(len(parts)*8).reshape(-1,8).bfloat16()
            packed = t, pos, [], [(5,21),(28,28+k)]
            q = dict(idx=torch.tensor(idx),sources=[[int(i)] for i in idx],meta=dict(name="wide",hw=[16,16]),
                     z=t[28:28+k])
            slots = [dict(idx=torch.tensor(ref)),q]
            ledger = dict(idx=idx.tolist(), adapted_sha256=audit.rs.signature(q["z"]))
            support = dict(idx=ref.tolist(),feature_sha256=audit.rs.signature(t[5:21]))
            for policy in audit.POLICIES:
                result,meta = transform(packed,slots,policy,return_meta=True)
                sig = audit.rs.signature(result[1])
                plan = audit.spatial(meta,policy,seq,support,ledger,sig,len(parts))
                self.assertEqual(plan["rope_idx"],meta["rope_idx"])
                with self.assertRaisesRegex(ValueError,"restored"):
                    audit.spatial(dict(meta,restored_sha256="bad"),policy,seq,support,ledger,sig,len(parts))

    def test_sparse_inversion_partition(self):
        singleton = [i*16 for i in range(16)]
        self.assertEqual(audit.order_stats(singleton,"h")["moved"],0)
        self.assertEqual(audit.order_stats(singleton,"v")["inversions"],120)
        ids = [0,2,14,19,21,64,80]
        self.assertEqual(sum(audit.order_stats(ids,a)["inversions"] for a in "hv"),21)
        self.assertEqual(audit.transform(ids,"both_h")["rope_idx"],sorted(x^15 for x in ids))
        self.assertNotEqual(audit.transform(ids,"order_h")["rope_idx"],ids)

    def test_factorial_and_negative_control(self):
        rows = [dict(category=str(i//4),loc=audit.QUADS[i%4],visibility="visible",view_id=i) for i in range(8)]
        by = defaultdict(dict)
        for r in rows:
            for mode in audit.POLICIES:
                target = audit.mirror(r["loc"],mode[-1]) if mode.startswith("rope_") else r["loc"]
                by[mode][r["view_id"]] = dict(raw=target,forced=target,
                    scores={q:float(target==q) for q in audit.QUADS},alarm=True,vis=True,type=True,
                    vis_gap=0.,loc_gap=1.,forced_type=True,tie=False)
        table = defaultdict(list)
        audit.specificity(table,dict(draws=32,seed=2),rows,by)
        values = {r["mode"]:r["value"] for r in table["specificity"] if r["metric"]=="raw"}
        self.assertEqual(values,dict(rope=1.,order=0.,both=0.,interaction=-1.))
        audit.contrasts(table,{},rows,[by[p] for p in ("identity","rope_h","order_h","both_h")],"h",32,2)
        f = next(r for r in table["follow"] if r["mode"]=="rope" and r["readout"]=="forced")
        self.assertEqual((f["mirror"],f["orth"],f["random_pair"],f["adjusted"]),(8,0,0.,1.))
        a = next(r for r in table["effects"] if r["effect"]=="interaction" and r["metric"]=="true_minus_mirror")
        self.assertEqual(a["delta"],2.)

    def test_no_defect_and_mirrored_labels(self):
        for truth in audit.QUADS:
            for axis in "hv":
                self.assertEqual(audit.category(truth,truth,axis),"truth")
                mirror = audit.mirror(truth,axis)
                self.assertEqual(audit.category(mirror,truth,axis),"mirror")
                self.assertEqual(audit.mirror(mirror,axis),truth)
        self.assertEqual(audit.category(audit.NONE,truth,"h"),"none")
        self.assertEqual(audit.category("invalid",truth,"h"),"invalid")

    def test_replay_detects_changed_scores(self):
        old = {i: (1,[1.,0.]) for i in range(1536)}
        new = old.copy()
        new[7] = 1,[1.,.25]
        r = audit.compare(old,new)
        self.assertEqual((r["first_changed"],r["logits_changed"],r["max_abs"]),(0,1,.25))


if __name__=="__main__":
    unittest.main()
