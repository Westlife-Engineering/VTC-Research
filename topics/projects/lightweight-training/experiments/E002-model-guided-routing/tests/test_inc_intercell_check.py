"""O3 acceptance tests using six small synthetic logs and no model forward."""
import base64
from copy import deepcopy
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from e002 import inc_intercell_check as c


def pair(tag):
    return [hashlib.sha256((tag+i).encode()).hexdigest() for i in "kv"]


def encode(d):
    return base64.b64encode(np.asarray(d,dtype="<f4").tobytes()).decode()


def fixture():
    rows = {}
    for arm in ("11","00","10","01","mask","value"):
        base = "00" if arm in ("00","01") else "11"
        prior = {"10":"00","01":"11","value":"00"}.get(arm,arm)
        anchor = arm in ("11","00")
        mass = .5 if base=="11" else .25
        after,tv = (0.,mass) if arm=="mask" else (
            (mass,0.) if anchor or arm=="value" else (.375,.25))
        ds = np.tile([mass,after,tv,0. if anchor else .5],(28,28,1))
        kv = [23,23] if arm in ("10","01") else [0,23] if arm=="value" else [0,0]
        t = dict(live=pair(arm),initial=pair("initial"+base),first=pair("first"+base),
                 prior=pair(prior) if arm!="mask" else None,checked=True,cache_checked=True,unchanged=True,
                 steps=2,edges=list(range(24)),changed=[0 if anchor else 23]*28,
                 errors=[[1e-7,.001,.001] for _ in range(28)],scales=[[1.,1.] for _ in range(28)],
                 kv_diff=[kv[:] for _ in range(28)],dose=encode(ds))
        rows[arm] = dict(arm=arm,trace=t,answer=dict(steps=2))
    return rows


class IntercellCheck(unittest.TestCase):
    def setUp(self):
        self.rows = fixture()
        self.images = {"11":pair("11"),"00":pair("00")}

    def measure(self):
        return {a:c.trace_evidence(r,self.images) for a,r in self.rows.items()}

    def test_complete_layers(self):
        measured = self.measure()
        previous = c.crosscheck(self.rows,measured,None)
        c.crosscheck(self.rows,measured,previous)
        layers = c.Layers()
        for _ in range(1440):
            layers.add(measured["value"])
        trace = list(layers.summary("ad","value"))
        self.assertEqual(len(trace),28)
        self.assertEqual(trace[-1]["changed_rows"],1440*23)
        self.assertEqual(trace[-1]["changed_keys"],0)
        self.assertEqual(trace[-1]["tv"],0)
        self.assertEqual(trace[-1]["strict_edges"],1440*276)
        layers.counts[-1,2] = 0
        with self.assertRaisesRegex(ValueError,"inert"):
            list(layers.summary("ad","value"))

    def test_mask_cache_and_substitutions(self):
        for arm,key,value in (
            ("11","live",pair("00")),("00","changed",[1]*28),("10","prior",pair("11")),
            ("01","kv_diff",[[0,22]]*28),("mask","prior",pair("11")),("mask","edges",list(range(1,25))),
            ("value","kv_diff",[[1,23]]*28),("value","changed",[24]*28),("10","steps",1),
            ("10","cache_checked",False),("01","unchanged",False),("11","checked",False),
            ("10","errors",[[0.,.03,.01]]*28),("01","errors",[[0.,0.,.01]]*28),
            ("mask","errors",[[3e-6,0.,0.]]*28),("mask","scales",[[1.,float("nan")]]*28)):
            with self.subTest(arm=arm,key=key),self.assertRaises(ValueError):
                r = deepcopy(self.rows[arm])
                r["trace"][key] = value
                c.trace_evidence(r,self.images)

    def test_dose_faults(self):
        for arm,i,x in (("mask",1,.01),("mask",2,.51),("11",3,.1),("value",2,.01),
                        ("01",1,.9),("10",0,-1.),("10",3,np.inf),("00",0,np.nan)):
            with self.subTest(arm=arm,i=i),self.assertRaises(ValueError):
                ds = c.dose(arm,self.rows[arm]["trace"]["dose"])
                ds[-1,-1,i] = x
                c.dose(arm,encode(ds))
        with self.assertRaises(ValueError):
            c.dose("11",encode([0.]*4))

    def test_menu_and_causality(self):
        measured = self.measure()
        previous = c.crosscheck(self.rows,measured,None)
        for key in ("initial","first","live"):
            with self.subTest(key=key),self.assertRaises(ValueError):
                rows = deepcopy(self.rows)
                rows["10"]["trace"][key] = pair("wrong")
                c.crosscheck(rows,measured,previous)
        measured["01"][0][0,12,0] += .01
        with self.assertRaises(ValueError):
            c.crosscheck(self.rows,measured,None)

    def test_anchor_must_match_full_answer_and_positions(self):
        prev = dict.fromkeys(c.k7.IDENTITY,"q")
        prev.update(model="qwen",input=dict(length=193),selection=dict(query_cells=list(range(24))),
                    support="R1",scores={"A":1.},answer=dict(steps=2),margin=2.,body_sha256="hash",asked_id="q")
        alt = dict(query_cells=list(range(24)),query_pixels="donor")
        parent = dict(prev,parent="j8",source=dict(selection=alt,kv=pair("00")),
                      bounds=[105,138,180,193],trace=dict(live=pair("11"),kv_diff=[[24,24]]*28))
        donor = dict(parent,scores={"A":2.})
        donor["ordinary"] = c.k7.response(donor)
        ends = {("111","base","q"):(parent,1),("000","base","q"):(donor,2)}
        for arm in self.rows:
            key = arm,"base","q"
            r = dict(donor if arm in ("00","01") else parent,**self.rows[arm])
            r.pop("ordinary",None)
            if arm in ("00","01"):
                r["selection"] = alt
            r.update(key=list(key),variant="base",status="passed",fingerprint="fp",seconds=.1,
                     replay=arm in ("11","00"),anchors={"111":1,"000":2},test="inc-intercell")
            args = key,"fp",prev,"j8",parent["bounds"],None,None,ends
            with patch.object(c,"answer",return_value=None):
                c.verify(r,*args)
                for bad in (dict(reused_from=1),dict(selection={}),dict(anchors={}),dict(replay=not r["replay"])):
                    with self.assertRaises(ValueError):
                        c.verify(dict(r,**bad),*args)
                if arm=="10":
                    bad = deepcopy(r)
                    bad["trace"]["kv_diff"][0] = [20,21]
                    with self.assertRaisesRegex(ValueError,"wrong initial"):
                        c.verify(bad,*args)
                if r["replay"]:
                    with self.assertRaisesRegex(ValueError,"endpoint mismatch"):
                        c.verify(dict(r,margin=1.),*args)


if __name__=="__main__":
    unittest.main()
