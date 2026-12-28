from collections import defaultdict
from copy import deepcopy
import json
import os
from pathlib import Path
import unittest

import numpy as np

from lt import share_order_audit as k


def summaries():
    def record(p):
        return dict(sha256=f"{int(100*p):064x}",by_field_layer=[[[p]*4 for _ in range(28)]])
    out = []
    for a in k.spec.SMOKE:
        actual = dict(D=.5,C=.2,L=.5)[a[1]] if a!="C4" else .5
        native = dict(D=.5,C=.2,O=.1)[a[0]]
        out.append(dict(arm=a,lengths=[140],end=105,native=record(native),actual=record(actual),
                        logits="1"*64,mass_error=1e-7,sum_error=1e-7))
    return out


class TestK5(unittest.TestCase):
    def test_donor_and_bounds(self):
        orig = summaries()
        k.trace(orig,k.spec.SMOKE,105,140)
        for a,key in (("CD","actual"),("DC","actual"),("OD","actual"),
                      ("DD_replay","native"),("CC_replay","actual")):
            v = deepcopy(orig)
            v[k.spec.SMOKE.index(a)][key]["sha256"] = "f"*64
            with self.assertRaises(ValueError):
                k.trace(v,k.spec.SMOKE,105,140)
        for a,layer,value in (("CL",0,.4),("CL",7,.1),("C4",1,.6),("C4",14,.4)):
            v = deepcopy(orig)
            v[k.spec.SMOKE.index(a)]["actual"]["by_field_layer"][0][layer] = [value]*4
            with self.assertRaises(ValueError):
                k.trace(v,k.spec.SMOKE,105,140)

    def test_content(self):
        row = dict(view_id="v",support_view_ids=["s"])
        ref = dict(meta=dict(name="pool",grid=[4,4]))
        idx = list(range(64))
        locks = defaultdict(dict)
        for a in ("CC","CL","C4"):
            m = dict(arm=a,core=idx[:16],active=idx[:16],scope="tail",source=a[1])
            q = dict(idx=idx,sources=[[i] for i in idx],feature_sha256="1"*64,
                     meta=dict(name="wide",hw=[16,16],k=64,key_share=m))
            t = dict(view_id="v",slots=[ref,q],positions=["position"])
            k.layout(row,t,"wide",a,locks)
            m["active"] = idx[16:32]
            with self.assertRaises(ValueError):
                k.layout(row,t,"wide",a,locks)

    def test_response(self):
        p = dict(option_order=["No","Yes"],pred="A",logits=[2.,1.])
        self.assertEqual(k.semantic(p),("No",-1.))
        y = np.array([[["No","No"]],[["Yes","Yes"]],[["Yes","No"]]])
        z = np.array([[[-2.,-1.]],[[3.,2.]],[[1.,-4.]]])
        rows = [dict(visibility=s) for s in ("normal","visible","visible")]
        r = k.matched(rows,y,z,np.array([[0,1],[2,0]]))
        self.assertEqual(r["pair_auc"].ravel().tolist(),[1.,.5])
        self.assertEqual(r["hit_four"].ravel().tolist(),[True,False])
        self.assertEqual(r["opposite"].ravel().tolist(),[False,True])
        p,old = k.legacy_pairs(rows,y,z,np.array([[0,1],[2,0]]),{0:"reverse",1:"forward",2:"reverse"})
        self.assertEqual(p.tolist(),[[2,0]])
        self.assertEqual(old["pair_auc_original"][0,0],0.)
        self.assertEqual(old["pair_auc_flip_delta"][0,0],1.)

    def test_interaction(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(3,2,7))
        z = k.changes(x)
        np.testing.assert_allclose(z["CC-DD"],z["content"]+z["share"])
        np.testing.assert_allclose(z["CD-DD"],z["CD-CL"]+z["CL-DD"])
        np.testing.assert_allclose(z["interaction"],x[...,1]-x[...,3]-x[...,2]+x[...,0])

    @unittest.skipUnless(os.environ.get("K5_SMOKE_TEST")=="1","registered smoke")
    def test_receipts(self):
        root = Path(os.environ["LT_ROOT"])
        rows,answers,means,locks,meta = k.collect(root)
        overlap = k.drift(root,rows,answers,locks,meta)
        self.assertEqual(len(rows),8)
        self.assertEqual(sum(r["n"] for r in overlap),40)
        self.assertEqual(sum(r["changed"] for r in overlap),0)
        self.assertEqual(sum(r["nonzero"] for r in overlap),23)
        self.assertEqual(max(r["max_abs"] for r in overlap),.25)
        json.dumps(meta,allow_nan=False)

    @unittest.skipUnless(os.environ.get("K5_SMOKE_TEST")=="1","registered O5 panel, synthetic responses")
    def test_full_null(self):
        _,rows = k.o5.panels(Path(os.environ["LT_ROOT"])/"manifests",[])
        pred,stats = {},{}
        for w in k.WEIGHTS:
            for n in k.ROUTES:
                for o in k.ORDERS:
                    x = np.zeros((len(rows),2,28,2))
                    order = ["Yes","No"] if o=="forward" else ["No","Yes"]
                    p = dict(option_order=order,logits=[0.,0.],pred="A")
                    pred[w,n,o] = {a:[p]*len(rows) for a in k.spec.ARMS}
                    stats[w,n,o] = {a:x for a in k.spec.ARMS}
        old = k.cs.load_panels(Path(os.environ["LT_ROOT"])/"manifests",("dev1","dev2"),1,[])
        original = {i:"forward" if row["questions"]["vis"]["option_ids"]["A"]=="Yes" else "reverse"
                    for i,row in enumerate(old["dev1"]+old["dev2"])}
        tables = k.summarize(rows,pred,stats,10,42,original)
        self.assertTrue(all(item["delta"]==0 for item in tables["effects"]))
        pooled = [r for r in tables["levels"] if r["panel"]=="pooled" and r["subset"]=="both"]
        self.assertEqual({(r["n"],r["value"]) for r in pooled if r["metric"]=="pair_auc"},{(775,.5)})
        self.assertEqual({r["value"] for r in pooled if r["metric"]=="hit_four"},{0.})
        prior = [r for r in tables["levels"] if r["subset"]=="K3_both"]
        self.assertEqual({(r["n"],r["groups"],r["products"],r["max_reuse"]) for r in prior},{(146,212,24,5)})
