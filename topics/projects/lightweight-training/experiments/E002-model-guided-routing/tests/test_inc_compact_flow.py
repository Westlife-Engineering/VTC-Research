"""M8 endpoint provenance including exact row collisions in the short arm."""
from collections import Counter
import copy
import json
import unittest
from unittest.mock import patch

from e002 import inc_compact as w, inc_compact_check as c


def make(h, kind, first, alias=True):
    key = "i::"+kind
    s,rid,fp = "R1","example","fingerprint"
    cells = list(range(12))
    inp = {"rows_ref":16,"rows_query":12}
    q = dict(question_id=key,kind=kind,view_id="i")
    d = {}
    rows,old,previous = [],None,{}
    for m in w.MODES:
        x = "b" if alias and m=="c" else m
        sel = dict(query_cells=cells,ref_anchors=c.base.ANCHORS,row_hashes=[1,2,x,4],
                   support=s,support_view_id=rid,template_sha256="t",pos_sha256="p",
                   endpoint=88,embeds_sha256=("f" if x=="i" else x)*64)
        match = "b" if x!=m else None
        source = w.origin(m,kind,h,match,first)
        z = {k:"example" for k in c.KEEP}
        z.update(q,arm=c.c.ARM,support=s,variant="base",key=[c.c.ARM,m,key],selection=sel,input=inp,
                 origin=source,fingerprint=fp,mode=m,seconds=.2,asked_id=key,test="inc-compact",
                 status="passed",answer=dict(steps=2,letter=x))
        d[m] = dict(rows=sel["row_hashes"],questions={key:dict(selection=sel,alias=match,origin=source)})
        if m=="a":
            old = copy.deepcopy(z)
            old.update(test="inc-native",key=[c.c.ARM,"base",key])
            for k in ("endpoint","embeds_sha256"):
                old["selection"].pop(k)
        if m in ("a","b") and h==c.c.X_MANIFEST and kind=="binary":
            previous[s,"i",m] = copy.deepcopy(z)
        if source in ("replay","new"):
            rows.append(z)

    def check():
        counters = Counter()
        raw = iter(json.dumps(t) for t in rows)
        with (patch.object(c,"packet",return_value=(inp,"t","p",88)),
              patch.object(c.base,"decode",side_effect=lambda z,*_:z["answer"]["letter"])):
            result = c.read_out(q,s,rid,first,h,d,None,old,previous,raw,fp,counters)
        assert next(raw,None) is None
        return result,counters
    return check,rows,d,previous


class Provenance(unittest.TestCase):
    def test_complete(self):
        for h in w.SIZES:
            for k in ("binary","type","location"):
                for first in (True,False):
                    for alias in (True,False):
                        check,rows,d,previous = make(h,k,first,alias)
                        result,counters = check()
                        self.assertEqual(list(result.values()),list("abbi" if alias else "abci"))
                        replay = 1+int(h==c.c.X_MANIFEST and k=="binary")
                        self.assertEqual(counters["replay" if first else "reuse"],replay)
                        self.assertEqual(counters["alias"],int(alias))
                        self.assertEqual(counters["tokens"],2*len(rows))

    def test_missing_old(self):
        sel = dict.fromkeys(("support","support_view_id","query_cells","ref_anchors","row_hashes",
                             "template_sha256","pos_sha256"),"x")
        old = dict(support="R1",variant="base",test="inc-native",key=[c.c.ARM,"base","q"],
                   question_id="q",asked_id="q",input={},selection=sel.copy())
        c.check_short(old,sel,"q",{},"R1")
        del old["selection"]["template_sha256"]
        with self.assertRaisesRegex(ValueError,"original"):
            c.check_short(old,sel,"q",{},"R1")

    def test_nonmatching(self):
        for k in range(5):
            check,rows,d,previous = make(c.c.X_MANIFEST,"binary",True)
            if k==0:
                rows[0]["answer"]["letter"] = "changed"
            if k==1:
                previous["R1","i","b"]["input"].clear()
            if k==2:
                d["c"]["questions"]["i::binary"]["alias"] = None
            if k==3:
                d["c"]["questions"]["i::binary"]["selection"]["embeds_sha256"] = "a"*64
            if k==4:
                rows[1]["key"][0]="x"
            with self.assertRaises(ValueError):
                check()


if __name__=="__main__":
    unittest.main()
