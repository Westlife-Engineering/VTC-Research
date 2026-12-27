"""Pure R126/TA10 identity, path and receipt guards."""
from copy import deepcopy
import hashlib
import unittest

from mask_plan import *
import mask_checks as checks
import overlap_verify as ov


def receipt(policy, audit=False):
    if policy == "native" and not audit:
        return None
    count = 2 if policy=="reuse" else 32
    b = 2304*2304
    item = dict(mode=policy, edge=672, patch_rows=2304, layers=32, global_blocks=[7,15,23,31],
                local_cu=[64*i for i in range(37)], global_cu=[0,2304],
                mask_shape=[1,2304,2304], mask_builds=count, mask_bytes_each=b,
                mask_bytes_built=b*count, mask_bytes_retained=2*b if count==2 else 0,
                source_sha=checks.SOURCE)
    if audit:
        import numpy as np
        owner=np.arange(2304)//64
        ref={"local":owner[:,None]==owner[None,:],"global":np.ones((2304,2304),bool)}
        item.update(verified_calls=32,mask_sha={k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in ref.items()},
                    visible={k:int(x.sum()) for k,x in ref.items()})
    return item


def row(arm):
    data = dict.fromkeys(ov.COMMON,0)
    data.update(id="x",arm=arm,ms=10,mask_record=receipt(mode(arm)))
    return data


class Audit(unittest.TestCase):
    def test_roster(self):
        for name in ARMS:
            self.assertIn(base(name),BASE)
        for invalid in ("native__Full","reuse__reuse__Full","bounds__ag","Full__","bounds__","resize616"):
            with self.assertRaises(AssertionError):
                base(invalid)

    def test_proofs(self):
        for policy in ("native","bounds","reuse"):
            checks.check_receipt(receipt(policy),policy)
            audit=receipt(policy,True)
            checks.check_receipt(audit,policy,audit=True)
            for k,v in (("visible",{}),("mask_sha",{}),("verified_calls",31),("global_cu",[1,2304]),
                        ("local_cu",[0,2304]),("mask_bytes_retained",1),("layers",30),("source_sha","0"*64)):
                with self.assertRaises(AssertionError):
                    checks.check_receipt(dict(audit,**{k:v}),policy,audit=True)

    def test_cross_method_and_bad_repeat(self):
        rows={("x",a):row(a) for a in ARMS}
        rows["x",opt(FULL)]["ms"]=42
        checks.check_same(rows, ARMS)
        for name,k,v in [(opt(FULL),"score",1),(step(OVERLAP),"steps",192),(PARENT,"bank_bytes",7),
                         (opt(SMALL),"position_hash","q"),(opt(PARENT),"mask_record",None)]:
            altered = deepcopy(rows)
            altered["x",name][k] = v
            with self.assertRaises(AssertionError):
                checks.check_same(altered,ARMS)

    def test_representative_native_key(self):
        for a in ARMS:
            v=checks.strip(row(a))
            self.assertEqual(v["arm"],base(a))
            self.assertNotIn("mask_record",v)
        with self.assertRaises(AssertionError):
            checks.strip(dict(row(opt(FULL)),mask_record=receipt("bounds")))

    def test_setup(self):
        setup=dict(tower=dict(source_sha=checks.SOURCE,version="4.49.0",layers=32,global_blocks=[7,15,23,31],
                              width=1280, heads=16, dtype="torch.bfloat16",edges=[532,616,672]),
                   library={a:{"toy":base(a)} for a in ARMS},resident_bytes=dict.fromkeys(ARMS,4),
                   execution_payload_bytes=8)
        checks.check_setup(setup)
        for k, v in (("library",{}),("execution_payload_bytes",0),("tower",{})):
            with self.assertRaises(AssertionError):
                checks.check_setup(dict(setup,**{k:v}))
        setup["library"][step(FULL)]["toy"]="ag"
        with self.assertRaises(AssertionError):
            checks.check_setup(setup)


if __name__=="__main__":
    unittest.main()
