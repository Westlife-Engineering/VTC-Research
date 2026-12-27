"""CPU-only synthetic controls for the conditional A-only exchange."""
from copy import deepcopy
from hashlib import sha256
import unittest
from unittest.mock import patch

import numpy as np

import packed_swap as p
import packed_swap_verify as v


def inputs(n=10):
    o=list(range(192))
    s={"id":"item","role":"A","sha256":"f"*64,"label":0}
    entries=[]
    for mode in ("O","P"):
        prefix="" if mode=="O" else "packed__"
        for a in p.BASE.values():
            r=dict(**{k:s[k] for k in ("id","role","sha256")},n=576,text_rows=37,grid=[24,24],k=192,
                arm=prefix+a,score=-1.,yes=-2.,no=-1.,selected=[i+(n if mode=="P" else 0) for i in o],
                position_hash="a"*64,position_hash_full="b"*64,ids_hash="c"*64,mask_hash="e"*64,
                visual_hash=("7" if mode=="O" else "8")*64,active_sha="9"*64,defect=None,hit=None)
            if a=="r94_11":
                r.update(signals=dict(pool=2.,cut=3.),branch="L",action="X_RO_2_FO")
            else:
                r.update(r=0.7,original_r=0.7,branch="single",action="ag")
            entries.append(r)
    return s,entries


class Exchange(unittest.TestCase):
    def test_sets_and_controls(self):
        rng=np.random.default_rng(42)
        for m in (0,1,9,10,96,191,192):
            v0=rng.permutation(576).tolist()
            o=sorted(v0[:192])
            new=sorted(v0[m:192+m])
            n,out=p.layouts("img",o,new)
            self.assertEqual(n,m)
            self.assertEqual((n,out),v.treatments("img",o,new))
            for k,ids in out.items():
                self.assertEqual(len(set(ids)-set(o)),0 if k in ("OO","PO") else m)
            for j in (1,2):
                c,u=(set(out[f"O{k}{j}"]) for k in ("C","U"))
                self.assertEqual(c-set(o),u-set(o))
                self.assertEqual(c&set(o),set(new)&set(o))
                self.assertFalse((c-set(o))&set(new))
            if m==96:
                self.assertNotEqual(out["OU1"],out["OU2"])
            elif m in (0,192):
                # The two extreme cases leave no choice of positions.
                self.assertEqual(out["OU1"],out["OU2"])
                self.assertEqual(out["OU1"],out["OC1"])
        with self.assertRaises(AssertionError):
            p.layouts("img",o[::-1],new)
        with self.assertRaises(AssertionError):
            p.layouts("img",o,sorted([*new[:-1],576]))

    def test_exact_trigger(self):
        def get(n,z=0):
            s,r=inputs(n)
            for rec in r[2:]:
                rec.update(score=-1.+z,yes=-2.+z)
            return p.register({"item":s},[({q["arm"] for q in r},r)])["item"]
        no=get(0)
        self.assertFalse(p.trigger({1:get(9)})[0])
        self.assertTrue(p.trigger({1:get(10)})[0])
        self.assertTrue(p.trigger({1:get(1,1/16)})[0])
        self.assertFalse(p.trigger({1:get(1,1/32)})[0])
        self.assertFalse(p.trigger({1:get(192,1),2:no,3:no,4:no,5:no})[0])
        self.assertTrue(p.trigger({1:get(192,1),2:no,3:no,4:no})[0])
        self.assertFalse(p.trigger({1:get(0,1)})[0])

    def test_wrong_identity_and_duplicate(self):
        s,r=inputs()
        arms={q["arm"] for q in r}
        def call(z):
            p.register({"item":s},[(arms,z)])
        with self.assertRaises(AssertionError):
            call(r+r[:1])
        with self.assertRaises(AssertionError):
            call(r[:-1])
        r[2]["role"]="calibration"
        with self.assertRaises(AssertionError):
            call(r)
        r[2].update(role="A",ids_hash="d"*64)
        with self.assertRaises(AssertionError):
            call(r)

    def test_crossed_endpoint_contract(self):
        s,stream=inputs()
        r=p.register({"item":s},[({q["arm"] for q in stream},stream)])["item"]
        features=np.arange(576*4,dtype=np.int32).reshape(576,4)
        positions=np.arange(613*3,dtype=np.int64).reshape(3,1,613)
        visual=np.arange(17,593)
        rec=dict(file="h",signature={k:stream[0][k] for k in
            ("n","text_rows","grid","ids_hash","mask_hash","position_hash_full","visual_hash")})
        batch=[]
        for key,a in p.BASE.items():
            ref=r["arms"][a]
            m,sets=p.layouts(s["id"],ref["O"]["selected"],ref["P"]["selected"])
            for c,ids in sets.items():
                vis=ref[c[0]]["visual_hash"]
                j=np.r_[0:17,visual[ids],593:613]
                h=sha256(positions[:,:,j].tobytes()).hexdigest()
                if len(c)==2:
                    ref[c[1]]["position_hash"]=h
                active=sha256(features[ids]).hexdigest() if c[0]=="O" else "9"*64
                arm=p.arm(key,c)
                val=dict(**rec["signature"],id="item",role="A",sha256=s["sha256"],base=a,condition=c,
                         m=m,cache_sha="h",layers=28,projected=229,k=192,steps=0,branch="single",
                         arm=arm,action=arm,readout_arm=arm,x=None,hit=None,defect=None,coverage=None,
                         position_hash=h,active_sha=active,yes=-2.,no=-1.,score=-1.,selected=ids,order=ids)
                val["visual_hash"]=vis
                batch.append(val)
        with patch("phase_verify.cache_inputs",return_value=(features,positions,visual)):
            v.group(s,r,rec,"bank","model",batch)
            for i,attr,value in ((4,"selected",[]),(0,"active_sha","f"*64),(3,"position_hash","2"*64),(2,"m",0)):
                broken=deepcopy(batch)
                broken[i][attr]=value
                with self.assertRaises(AssertionError):
                    v.group(s,r,rec,"bank","model",broken)


if __name__=="__main__":
    unittest.main()
