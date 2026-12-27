"""Adversarial tests for acceptance of frozen interventions."""
from unittest import TestCase
import numpy as np
import torch
from test_surgery import features,LOW_FIXED,LOW_LINEAR,SIDE
from arm_checks import VISUAL,EVIDENCE,surgical,dynamic,risk_check,reduced_check
from control import digest
import surgery,route_arms,recursive


def record(result,name,k=192):
    order,info=result
    return dict({**dict.fromkeys([*VISUAL,*EVIDENCE],0),**info},k=k,arm=name,
                order=order.tolist(),selected=sorted(order.tolist()))


class ArmChecks(TestCase):
    def test_survival(self):
        for branch in (LOW_FIXED,LOW_LINEAR,SIDE,"U","tied"):
            f=features(branch if branch!="tied" else "U",192,tie=branch=="tied")
            for base in ("P61-160510","merger-only"):
                parent=record(route_arms.pick(f,base,192,inspect=True),base)
                for arm,(p,cut) in surgery.SPECS.items():
                    if base!=p:
                        continue
                    r=record(surgery.pick(f,arm,192),arm)
                    surgical(arm,r,parent)
                    bad=dict(r,residual_used=not r["residual_used"])
                    with self.assertRaises(AssertionError):
                        surgical(arm,bad,parent)
                    if cut=="identity":
                        with self.assertRaises(AssertionError):
                            surgical(arm,dict(r,score=1),parent)

    def test_dynamic(self):
        f=features(LOW_LINEAR,192)
        f.transferred=0;f.saved={}
        f.bank.normal=np.random.default_rng(42).uniform(.1,.98,(8,4,576)).astype("f")
        f.bank.dist=np.partition(f.bank.normal[:,0],-2,axis=1)[:,-2].copy()
        ref=record(route_arms.pick(f,"ag"),"ag")
        m=record(route_arms.pick(f,"merger-only",inspect=True),"merger-only")
        for arm in recursive.arms():
            r=record(recursive.pick(f,arm),arm)
            dynamic(arm,r,ref,m)
            with self.assertRaises(AssertionError):
                dynamic(arm,{**r,"order":r["order"][::-1]},ref,m)
        r=record(route_arms.pick(f,"shuffle",permuted=ref["r"]),"shuffle")
        risk_check("shuffle",r,ref,ref["r"])
        with self.assertRaises(AssertionError):
            risk_check("shuffle",{**r,"score":3},ref,ref["r"])

    def test_subbank(self):
        meta=dict(merger_sha="x",pinned=False,resident_bytes=123)
        parent=dict.fromkeys(EVIDENCE,0)
        parent["order"]=[3];parent["r"]=0.5
        truth=dict(maps_sha="y")
        record=dict(**parent,arm="ag_cover_16",maps_sha="y",second=.3,search_n=12,risk_n=12,
                    k=192,steps=192,original_r=.5,search_reduced=False,risk_reduced=False,
                    bank_signature=digest(dict(meta,pinned=True)),resident_bytes=123,
                    route_reused=False,search_reused=False,bank_bytes=12*576*3584*2,branch="single")
        reduced_check("ag_cover_16",record,parent,truth,12,{},meta)
        for replacement in (dict(search_n=16),dict(search_reduced=True),dict(bank_signature="other")):
            with self.assertRaises(AssertionError):
                reduced_check("ag_cover_16",dict(record,**replacement),parent,truth,12,{},meta)
