import io
import unittest
from collections import Counter,defaultdict
from unittest.mock import patch

import numpy as np

from e002 import inc_compete_check as check

w = check.w


class Competition(unittest.TestCase):
    def test_files(self):
        self.assertEqual(w.ARMS,tuple("aymesqwd"))
        self.assertEqual(w.ARMS,w.vision.ARMS)
        self.assertTrue(all((w.EXP/k).is_file() for k in w.FILES))
        self.assertEqual(w.v6.SUP,dict(R1=("a","b"),R2=("c","d")))

    def test_alias(self):
        q = dict(question_id="question",kind="binary")
        entry = dict(model="qwen",support="R1",row_hashes=["0"*64]*4)
        expected = dict(row_hashes=entry["row_hashes"],endpoint=100)
        sel = dict(expected,embeds_sha256="1"*64)
        links = {a:dict(selection=sel,alias="a",origin="alias") for a in w.ARMS}
        links["a"] = dict(selection=sel,alias=None,origin="reuse")
        doc = dict(trace=dict(rows={a:"0"*64 for a in w.ARMS}),questions={"question":links})
        prior = dict(selection=sel)
        count = Counter()

        def read():
            return check.tm.read_out(q,entry,prior,{},None,doc,False,io.BytesIO(b""),"fp",count,
                                     arms=w.ARMS,test=w.TEST,rows_key="trace")

        with patch.object(check.tm,"baseline",return_value=({},expected,prior)), \
             patch.object(check.tm.base,"decode",return_value=True):
            self.assertEqual(len(read()),8)
            self.assertEqual(count,Counter(reuse=1,alias=7))
            doc["trace"]["rows"]["d"] = "e"*64
            with self.assertRaisesRegex(ValueError,"packed input"):
                read()

    def test_doses(self):
        doses = {a:dict(changed_rows=48,changed_cells=12,l2_mean=5.5,cell_l2=list(range(12)),
            head_mass=[6.]*16,head_alpha_sum=[24.]*16,head_energy=[3.]*16,head_actual_energy=[4.]*16)
            for a in w.op.ARMS}
        block = dict(cell_mean=[.25]*12)
        t = dict(op=dict(dose=doses,p=block,alpha=block,head_p=[.25]*16,head_mean=[.5]*16,
                         head_std=[.05]*16,total=1),rows={a:a for a in w.ARMS})
        result = defaultdict(list)
        cov = np.zeros(576)
        cov[::3] = .5
        for tag in ("visible","normal"):
            head = dict(role=tag,support="R1",pair_id="p")
            check.physical(result,head,t,cov if tag=="visible" else None,list(range(12)))
        outputs = list(check.geometry(result))
        def one(source,key,**conditions):
            rows = [z for z in outputs if z["source"]==source and z["metric"]==key and
                    all(z[k]==v for k,v in conditions.items())]
            self.assertEqual(len(rows),1)
            return rows[0]
        self.assertEqual(one("heads","mass",arm="y",head=7,role="normal")["mean"],.125)
        self.assertEqual(one("doses","energy",arm="y",role="normal")["sum"],48.)
        self.assertEqual(one("cells","alpha",level="untouched")["n"],8)
        self.assertEqual(one("cells","d_l2",level="touched")["mean"],4.5)
        self.assertEqual(one("cells","d_l2",level="normal")["mean"],5.5)

    def test_wrong_donor(self):
        h = dict(view_id="v")
        entry = dict(ref="a",query_cells=[0],row_sha="x",query_pixels="q",query_sha="z",row_hashes=[1,2,3])
        t = {k:dict(pixels=px,z="z",sha256=k) for k,px in (("query","q"),("ref","1"),("wrong","2"))}
        t["rows"] = dict(a=3)
        z = dict(h,status="passed",key=["v"],model="qwen",refs=["a","b"],cells=[0],row_sha="x",
            trace=t,questions={})
        refs = {"a":("1","z"),"b":("2","z")}
        with patch.object(w.vision,"check_trace"):
            check.identity(z,entry,[],refs,{},["a","b"],h)
            with self.assertRaisesRegex(ValueError,"identity"):
                check.identity(z,entry,[],refs,{},["a","d"],h)
            t["wrong"]["pixels"] = "1"
            with self.assertRaisesRegex(ValueError,"stock"):
                check.identity(z,entry,[],refs,{},["a","b"],h)
