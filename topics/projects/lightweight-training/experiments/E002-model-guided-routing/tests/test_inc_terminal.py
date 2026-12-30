import io
import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

from e002 import inc_terminal_check as check

op = check.op


class Terminal(unittest.TestCase):
    def test_differences(self):
        x = [None]*14
        sides = {"visible": (1,0,list(np.arange(14)/16),x),
                 "normal": (1,0,[.5]*14,x)}
        self.assertEqual(check.differences(sides,"a"),dict(n_mixed=1,n_selected=0,h31=-.5,
                        h32=1/16-.5,selected31=None,selected32=None))
        self.assertIsNone(check.differences(sides,"J3-")["h32"])
        self.assertEqual(check.differences(sides,"J3")["h32"],13/16-.5)
        sides["visible"] = (0,0,x,x)
        with self.assertRaisesRegex(ValueError,"unaligned"):
            check.differences(sides,"a")

    def test_rank(self):
        mixed = np.zeros((576,4),bool)
        mixed[7,0] = True
        mixed[5] = True
        d = np.zeros((14,576,4),np.float32)
        d[0,7,0] = 1.
        d[1,7,0] = -1.
        prior = dict(n_mixed=1,n_selected=0,h31="1.0",h32="0.0",selected31="",selected32="")
        n,k,v,s = check.rank_check(mixed,[5],d,prior)
        self.assertEqual((n,k,v[:3],s),(1,0,[1.,0.,.5],[None]*14))
        with self.assertRaisesRegex(ValueError,"M7 masks"):
            check.rank_check(mixed,[7],d,prior)

    def test_replay_and_alias(self):
        q = dict(question_id="old",kind="binary")
        entry = dict(model="ad",support="R1",row_hashes=["0"*64]*4)
        expected = dict(row_hashes=entry["row_hashes"],endpoint=98)
        sel = dict(expected,embeds_sha256="1"*64)
        links = {a:dict(selection=sel,alias="a",origin="alias") for a in op.ARMS}
        links["a"] = dict(selection=sel,alias=None,origin="reuse")
        doc = dict(angle=dict(rows={a:"0"*64 for a in op.ARMS}),questions={"old":links})
        prior = dict(selection=sel)
        count = Counter()

        def read():
            return check.read_out(q,entry,prior,{},None,doc,False,io.BytesIO(b""),"fp",count)

        with patch.object(check,"baseline",return_value=({},expected,prior)), \
             patch.object(check.base,"decode",return_value=True):
            self.assertEqual(len(read()),37)
            self.assertEqual(count,Counter(reuse=1,alias=36))
            links["F1"]["selection"] = dict(sel,embeds_sha256="f"*64)
            with self.assertRaisesRegex(ValueError,"embedding changed"):
                read()
            links["F1"]["selection"] = sel
            doc["angle"]["rows"]["F1"] = "d"*64
            with self.assertRaisesRegex(ValueError,"packed input"):
                read()

    def test_combined_batches(self):
        self.assertEqual(check.pooled(dict(hit10=8,fp5_n=9,t5=.5,pool_hit10=2,hits=5)),dict(
            combined_batches_hit10=8,combined_batches_fp5_n=9,combined_batches_t5=.5,pool_hit10=2,hits=5))

    def test_files(self):
        self.assertEqual(op.NATURAL,check.vision.MODES)
        self.assertEqual(14*576*4*4,check.w.DISTANCE)
        self.assertTrue(all((check.w.EXP/k).is_file() for k in check.w.FILES))
