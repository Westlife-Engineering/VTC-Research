"""R138/TA11. Regression tests for cross-policy invariants and error limits."""
from copy import deepcopy
import unittest

import packed_checks as pc
import packed_plan as p
import packed_verify as pv
import packed_window as pw


def receipt(audit):
    n = 2304
    obj = pw._metadata(n,dict(local=list(range(0,n+1,64)),**{"global":[0,n]}),32,28,4)
    if audit:
        local,full,dense = pw._digests(n,64)
        m = dict(finite=True,max_abs=.004,max_abs_ref=2.,l2_relative=.001,n_changed=77)
        entries = []
        for i in pw.LOCAL:
            ref = m.copy() if i in pw.PROBES else None
            entries.append(dict(layer=i,**m,packed_fp64=deepcopy(ref),dense_fp64=deepcopy(ref),
                                packed_shape=[576,64,80],restored_shape=[16,n,80]))
        obj.update(verified_calls=32,dense_checks=28,fp64_checks=2,
                   mask_sha={"local":local,"global":full},dense_local_sha=dense,drift=entries,
                   visible={"local":n*64,"global":n*n})
    return obj


def requests():
    z = dict.fromkeys(pc.INPUT,"sample")
    z.update(n=576,grid=[24,24],text_rows=37,role="A")
    return {("sample",a):dict(z,arm=a,visual_hash=a.split("__")[0]) for a in p.ARMS}


class Proofs(unittest.TestCase):
    def test_limit_applies_to_each_comparison(self):
        r = receipt(True)
        r["drift"][12]["l2_relative"] = .02
        self.assertEqual(len(pv.drift(r)),32)
        for i,kind in ((12,None),(0,"dense_fp64"),(-1,"packed_fp64")):
            bad=deepcopy(r)
            z=bad["drift"][i]
            if kind:
                z=z[kind]
            z["l2_relative"]=.020001
            with self.assertRaises(AssertionError):
                pv.drift(bad)

    def test_policy_and_input(self):
        data=requests()
        pc.check_same(data,p.ARMS)
        a=p.QUALITY[0]
        for k,value in (("arm",p.reuse(p.base(a))),("ids_hash","other"),
                        ("position_hash_full","other"),("visual_hash","reuse"),("id","other")):
            z=deepcopy(data)
            z["sample",a][k]=value
            with self.assertRaises(AssertionError):
                pc.check_same(z,p.ARMS)
        data.pop(("sample",a))
        with self.assertRaises(AssertionError):
            pc.check_same(data,p.ARMS)

    def test_timing_and_quality_metadata(self):
        original=dict(arm=p.QUALITY[1],id="s1",visual_hash="v",score=2.,mask_record=receipt(False))
        quality=dict(original,active_sha="v",check=None,hit=3,defect=4,coverage=.75)
        clock=dict(original,pass_id=0,request=2,pid=42,peak_bytes=88,ms=100.)
        self.assertEqual(pc.payload(clock),pc.quality_view(quality))
        self.assertNotEqual(pc.payload(dict(clock,score=1.)),pc.quality_view(quality))
        self.assertNotEqual(pc.payload(dict(clock,extra=1)),pc.quality_view(quality))
        self.assertEqual(pc.unwrap(original),dict(arm="Full",id="s1",visual_hash="v",score=2.))
        with self.assertRaises(AssertionError):
            pc.unwrap(dict(original,arm=p.reuse("Full")))
        with self.assertRaises(AssertionError):
            pc.quality_view(dict(quality,arm=p.reuse("Full")))
        with self.assertRaises(AssertionError):
            pc.unwrap(dict(original,mask_record=receipt(True)))

    def test_plan_and_control(self):
        self.assertEqual(len(p.PAIRS),9)
        self.assertEqual(p.parents("R138")[p.reuse("Full")],"R01")
        self.assertEqual(p.parents("R138")[p.packed("Full")],"R138")
        with self.assertRaises(AssertionError):
            p.base("packed__reuse__Full")
        with self.assertRaises(AssertionError):
            pc.check_library(p.reuse("Full"),"test",dict(tensor_bytes=1,resident_bytes=1,statistic_bytes=0))

    def test_actual_position_after_selection(self):
        from types import SimpleNamespace
        import torch
        from packed_worker import checked
        p=SimpleNamespace(qpos=torch.arange(15,591),pos=torch.arange(3*613).reshape(3,1,613),
                          hidden=torch.zeros(1,613,3584,dtype=torch.bfloat16),
                          inputs=torch.zeros((1,613),dtype=torch.long))
        p.inputs[0,p.qpos]=151655
        p.query=p.hidden[0,p.qpos]
        checked((p,None,{},(0.,0.,0.,p.pos)))
        keep=torch.arange(0,576,3)
        indices=torch.cat((torch.arange(15),15+keep,torch.arange(591,613)))
        actual=p.pos[:,:,indices]
        checked((p,keep,{},(0.,0.,0.,actual)))
        bad=actual.clone()
        bad[:,:,17]+=1
        with self.assertRaises(AssertionError):
            checked((p,keep,{},(0.,0.,0.,bad)))
