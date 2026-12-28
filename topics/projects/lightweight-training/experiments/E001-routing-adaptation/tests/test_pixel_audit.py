"""CPU-only counterexamples for the X2 scorer. No task files or model loads."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import numpy as np
import torch

from lt import pixel_audit as pa


def row(i,visibility="visible",axis="h"):
    q = pa.QUADS[i%4]
    other = pa.mirror(q,axis)
    choices = {"vis":["Yes","No"],"type":["HS","CH",pa.NONE],"loc":[*pa.QUADS,pa.NONE],
               "binding":[f"{kind}@{loc}" for kind in ("HS","CH") for loc in (q,other)]+[pa.NONE]}
    questions = {}
    for f,menu in choices.items():
        target = (menu.index(q) if f=="loc" else 0) if visibility=="visible" else len(menu)-1
        letters = list("ABCDE"[:len(menu)])
        questions[f] = dict(letters=letters,option_ids=dict(zip(letters,menu)),
                            target=target,semantic_answer=menu[target])
    return dict(view_id=str(i),category=str(i//4),loc=q if visibility=="visible" else pa.NONE,
                visibility=visibility,mask_pixels=int(visibility=="visible"),questions=questions)


def answer(r,plan,behavior="query",abstain=False):
    axis = pa.PLANS[plan][{"query":0,"ref":1}.get(behavior,0)] if behavior!="fixed" else "identity"
    pred = {}
    for f,q in r["questions"].items():
        menu = list(q["option_ids"].values())
        target = q["semantic_answer"]
        if axis!="identity" and target!=pa.NONE:
            if f=="loc":
                target = pa.mirror(r["loc"],axis)
            elif f=="binding":
                target = "HS@"+pa.mirror(r["loc"],axis)
        if target not in menu:
            target = pa.NONE
        logits = [3 if x==target else 0 for x in menu]
        if abstain and f=="loc":
            logits[-1] = 4
        pred[f] = dict(pred=q["letters"][int(np.argmax(logits))],logits=logits,option_order=menu)
    return pa.decode(r,pred,plan)


class TestPixelAudit(unittest.TestCase):
    def test_key_and_margin(self):
        r = row(0)
        orig = answer(r,"identity")
        h = answer(r,"query_h",abstain=True)
        self.assertEqual(h["loc"]["truth"],"upper-right")
        self.assertEqual(h["binding"]["truth"],"HS@upper-right")
        self.assertEqual(answer(r,"ref_h")["loc"]["truth"],"upper-left")
        self.assertEqual(answer(r,"both_v")["loc"]["truth"],"lower-left")
        self.assertIsNone(answer(r,"both_v")["binding"]["truth"])
        a = pa.metrics(r,h,orig,"h")
        self.assertTrue(a["forced_loc"] and not a["loc"] and not a["singles"])
        self.assertEqual((a["loc_margin"],a["forced_margin"]),(-1,3))
        with self.assertRaisesRegex(ValueError,"uncovered"):
            pa.metrics(r,answer(r,"query_v"),orig,"v",True)

    def test_negative(self):
        for tag in ("normal","invisible"):
            r = row(0,tag)
            for p in pa.PLANS:
                ans = answer(r,p)
                a = pa.metrics(r,ans,ans,"v")
                self.assertTrue(a["singles"] and not a["alarm"])
                self.assertNotIn("forced_loc",a)
                self.assertTrue(pa.metrics(r,ans,ans,"v",True)["all_four"])

    def test_specificity(self):
        rows = [row(i) for i in range(8)]
        for behavior,expected in (("query",1),("ref",-1),("fixed",0)):
            by = {p:{r["view_id"]:answer(r,p,behavior) for r in rows} for p in pa.PLANS}
            result = list(pa.specificity(rows,by,10,4,{}))
            def get(basis,effect):
                return next(x for x in result if x["basis"]==basis and x["effect"]==effect
                            and x["anchor"]=="truth" and x["metric"]=="raw")
            for basis in ("observed","excess"):
                x = get(basis,"query_minus_ref")
                self.assertEqual((x["value"],x["lo"],x["hi"]),(expected,expected,expected))
                self.assertEqual(get(basis,"interaction")["value"],0)
            self.assertEqual(get("within_product_null","query_minus_ref")["value"],0)

    def test_product_bias(self):
        rows = [row(0),row(4)]
        by = {p:{r["view_id"]:answer(r,p) for r in rows} for p in pa.PLANS}
        result = list(pa.specificity(rows,by,10,4,{}))
        self.assertTrue(all(x["value"]==0 for x in result if x["basis"]=="excess"))

    def test_axes(self):
        self.assertEqual([pa.quadrant(i) for i in (0,15,240,255)],list(pa.QUADS))
        idx = [0,1,2]
        self.assertEqual(pa.overlap(idx,[13,14,15],"h"),1)
        self.assertEqual(pa.overlap(idx,[13,14,15],"v"),0)
        self.assertEqual(pa.overlap(idx,[242,243,244],"v"),1/3)

    def test_factorial(self):
        z = [[dict(x=x) for x in (0,1,1,1)] for _ in range(3)]
        effects = {r["effect"]:r for r in pa.paired(z,["a","a","a"],100,42,{})}
        self.assertEqual(effects["interaction"]["delta"],-1)
        self.assertEqual(effects["query"]["up"],3)
        self.assertIsNone(effects["ref_after_query"]["lo"])

    def test_summary(self):
        rows = [row(0),row(1,axis="v"),row(2,"normal"),row(3,"invisible")]
        values = {(ad,p):{r["view_id"]:answer(r,p) for r in rows} for ad in pa.V0 for p in pa.PLANS}
        locks = {"raw":{},"map":{}}
        for r in rows:
            for p in pa.PLANS:
                locks["raw"][r["view_id"],p] = (list(range(64)),"dummy")
                locks["map"][r["view_id"],p] = list(range(64))
        tables = pa.summarize({"dev1":rows},values,locks,20,3)
        self.assertEqual({r["eligible"] for r in tables["coverage"] if r["subset"]=="visible"},{1})
        self.assertTrue(all(r["n"]==1 for r in tables["binding"] if r["subset"]=="visible"))
        self.assertTrue(all(r["after"]==1 for r in tables["effects"] if r["metric"]=="singles"
                            and r["effect"] in pa.MODES))
        self.assertTrue(any(r["source"]=="truth" and r["target"]=="mirror" and r["n"]==2
                            for r in tables["moves"]))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            pa.save(path,tables,dict(groups=len(rows)))
            for filename,sha in pa.read(path/"summary.json")["outputs"].items():
                self.assertEqual(pa.digest(path/filename),sha)
            with self.assertRaises(FileExistsError):
                pa.save(path,tables,{})

    def test_trace_and_pixels(self):
        y,x = np.indices((1024,1024))
        image = Image.fromarray(np.stack((x,y,x+y),axis=2).astype(np.uint8))
        native = pa.LOW.rgb(image)
        r = dict(image="img#"+"a"*64,image_sha256="a"*64,view_id="q",
                 supports=["ref#"+"b"*64],support_sha256s=["b"*64],support_view_ids=["r"])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wrapper = pa.pm.PixelMirrorHost(pa.SimpleNamespace(side=448,n=256,taps=(16,)),"ref_h")
            trace = root/"preprocess.json"
            trace.write_text(pa.json.dumps([wrapper.trace(r)]))
            (root/"evidence.json").write_text(pa.json.dumps({trace.name:dict(sha256=pa.digest(trace))}))
            pa.validate_trace(root,"ref_h",[r])
            with self.assertRaisesRegex(ValueError,"trace"):
                pa.validate_trace(root,"query_h",[r])
            cache = root/"cache/vision-448"
            (cache/pa.pm.VERSION).mkdir(parents=True)
            data = dict(hw=(16,16),z=torch.zeros(256,3584,dtype=torch.bfloat16),
                        h16=torch.zeros(256,4,1280,dtype=torch.bfloat16))
            for axis in ("identity","h","v"):
                key = pa.pm.cache_key("q",r["image_sha256"],axis)
                ident = pa.pm._ident(key)
                folder = cache if axis=="identity" else cache/pa.pm.VERSION
                path = folder/(ident+".pt")
                pixels = pa.pm.mirror_rgb(native,axis)
                item = dict(key=key,id=ident,data=data,native_rgb_sha256=pa.sha256(native.tobytes()).hexdigest(),
                            rgb_sha256=pa.sha256(pixels.tobytes()).hexdigest())
                torch.save(item,path)
            with patch.object(pa,"load_image",return_value=image):
                _,rows = pa.read_rgb(root,r["image"],"q",r["image_sha256"])
                self.assertEqual(len({a["rgb_sha256"] for a in rows}),3)
                item["rgb_sha256"] = item["native_rgb_sha256"]
                torch.save(item,path)
                with self.assertRaisesRegex(ValueError,"pixel mismatch"):
                    pa.read_rgb(root,r["image"],"q",r["image_sha256"])

    def test_cache_selection(self):
        h = torch.zeros(256,4,1280,dtype=torch.bfloat16)
        s = h.clone()
        s[:,:,0] = 1
        h[64:,:,0] = 1
        h[:64,:,1] = 1
        q = dict(z=torch.arange(256),h16=h)
        idx = list(range(64))
        expected = pa.rs.signature(q["z"][idx])
        self.assertEqual(pa.wide_check(q,dict(h16=s),idx,expected,[1]*64)["cpu_top64_overlap"],64)
        with self.assertRaisesRegex(ValueError,"CPU wide"):
            pa.wide_check(q,dict(h16=s),idx,expected,[0]*64)
        with self.assertRaisesRegex(ValueError,"BF16"):
            pa.wide_check(q,dict(h16=s),idx,"bad",[1]*64)


if __name__=="__main__":
    unittest.main()
