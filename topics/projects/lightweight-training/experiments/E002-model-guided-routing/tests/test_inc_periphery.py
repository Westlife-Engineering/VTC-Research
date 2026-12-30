import io
from collections import Counter
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from e002 import inc_periphery_summary as main

check = main.check
w = main.w


def question(kind,truth):
    options = w.questions.OPTIONS[kind]
    m = dict(zip("ABCDEFGHI",options))
    body = w.questions.body(kind,m)
    return dict(question_id="v::"+kind,body=body,menu=m,options={x:options[y] for x,y in m.items()},
                prefix="prompt",prompt="prompt\n"+body,truth_semantic=truth,
                truth_letter=w.questions.letter(m,truth),kind=kind,product="p",camera="c",max_new_tokens=4,
                stem=w.questions.STEMS[kind],small_batch=False)


class Periphery(unittest.TestCase):
    def test_continuation_header_and_order(self):
        child,parent = Path("child"),Path("parent")
        pairs = child/"work/periphery01/peradR1-00/pairs.json"
        graph = {("i","R1"):[1],("j","R1"):[1,2],("k","R1"):[1,2,3],("i","R2"):[1,2]}
        with patch.object(w,"history",return_value=parent),patch.object(w,"digest",side_effect=str), \
             patch.object(w.base.design,"index",return_value=graph) as load:
            cfg = w.header(child/"dataset",pairs,"R1","ad")
            self.assertEqual(w.order(child),["k","j"])
        load.assert_called_once_with(parent)
        self.assertEqual(cfg["source"],str(child/"dataset"))
        self.assertEqual(cfg["pairs"],str(pairs))
        self.assertIn("e002/inc_resume.py",cfg["files"])
        self.assertTrue(all(Path(p).is_relative_to(parent/"summary") for p in cfg["parents"].values()))

    def test_common(self):
        for k in w.KINDS:
            first = next(iter(w.questions.OPTIONS[k]))
            q = question(k,first)
            z = question(k,w.questions.NONE)
            normal,visible = w.common(z,z),w.common(q,z)
            for name in w.MENUS:
                self.assertEqual(normal[name]["body"],visible[name]["body"])
                self.assertNotEqual(normal[name]["truth_letter"],visible[name]["truth_letter"])
            self.assertEqual(visible["shift"]["question_id"],q["question_id"])
            with self.assertRaisesRegex(ValueError,"foreign"):
                w.common(q,dict(z,camera="other"))
        self.assertTrue(all((w.EXP/f).is_file() for f in w.FILES))

    def test_menus_and_library(self):
        q = question("location","upper-left")
        z = dict(scores={k:-2. for k in q["menu"]},letter="A",first=32,library=36,
                 pred=None,correct=False,invalid=True,tie=True,changed_tie=True,gate=0.)
        row = check.semantic(z,q)
        self.assertEqual(row["first"],"upper-left")
        self.assertEqual(row["library"],w.questions.NONE)
        self.assertEqual((row["pred"],row["invalid"]),("",1))

    def test_alias(self):
        q = question("type","AK")
        expect = dict(row_hashes=["x","y","z","v"],template_sha256="h",pos_sha256="p",endpoint=33)
        sel = dict(expect,embeds_sha256="a"*64)
        inp = dict(rows_query=350)
        k1 = "b","base","a",q["question_id"]
        k2 = "c","base","a",q["question_id"]
        plans = [dict(key=list(k),alias=list(k1) if k==k2 else None,selection=sel) for k in (k1,k2)]
        prior = dict(model="ad",support="R1",pair_id="a",view_id="v",role="normal")
        row = dict(key=list(k1),origin="new",test=w.TEST,fingerprint="fp",variant="a",peer="b",model="ad",
                   support="R1",selection=sel,input=inp,menu_source="s",menu_id="base",question_id=k1[-1],
                   asked_id=k1[-1],small_batch=False,status="passed",seconds=1.,answer=dict(steps=3))
        tasks = ({(k,"type"):"AK" for k in "abc"},{"a":"s"},None)
        cnt = Counter()
        def run():
            return list(check.read_out(dict(plans=plans),prior,tasks,[],None,
                        io.BytesIO(json.dumps(row).encode()),"fp",cnt))
        with patch.object(check,"ordered",return_value=[(k,q,inp,expect) for k in (k1,k2)]), \
             patch.object(check.tm.base,"decode",return_value={}),patch.object(check,"semantic",return_value={}):
            self.assertEqual([x["alias"] for x in run()],[0,1])
            self.assertEqual(cnt,Counter(alias=1,new=1,generations=1,tokens=3,tests=2))
            plans[-1]["selection"] = dict(sel,embeds_sha256="b"*64)
            with self.assertRaisesRegex(ValueError,"embeddings differ"):
                run()

    def test_tensor_assembly(self):
        from itertools import product
        edges = [("a","b")]
        options = list(w.questions.OPTIONS["location"])
        rows = []
        p = {i:{s:dict(view_id=i+s) for s in check.SIDES} for i in "ab"}
        mask = {(i,"location"):options[j] for j,i in enumerate("ab")}
        graph = {("a","b"):dict(readable=[1]),("b","a"):dict(readable=[1])}
        for m,s,(i,j),u,a,t in product(w.MODELS,w.SUPPORTS,graph,w.MENUS,w.ARMS,check.SIDES):
            target = mask[i,"location"]
            truth = target if t=="visible" else options[-1]
            rows.append(dict(model=m,support=s,pair_id=i,peer=j,view_id=i+t,menu=u,arm=a,kind="location",
                target=target,other=mask[j,"location"],role=t,n_u=1,pred=truth,truth=truth,correct=1,invalid=0,
                **{"score_"+k:-np.log(len(options)) for k in options}))
        def parse(x):
            return main.arrays(x,"location",options,edges,graph,p,mask)
        scores,actual = parse(rows[::-1])
        self.assertEqual(scores.shape,(2,2,1,2,2,5,2,5))
        self.assertTrue(np.all(actual[:,:,:,1,:,:,0]==1))
        self.assertTrue(np.all(actual[...,1]==4))
        with self.assertRaisesRegex(ValueError,"duplicate"):
            parse(rows+rows[:1])
        with self.assertRaisesRegex(ValueError,"missing edge"):
            parse(rows[:-1])
