"""Use the V4 physical operator in the C1 readout path, with a small mocked reader."""
from collections import Counter
from io import BytesIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from e002 import inc_magnitude as w, inc_recipient as worker, inc_recipient_check as verify
from e002.runlog import tensor_digest


class Contract(unittest.TestCase):
    def setUp(self):
        self.study = w.Magnitude.__new__(w.Magnitude)
        self.model = "qwen"
        self.q = {k:k for k in w.base.b8.KEEP}
        self.q.update(prefix="q",body="body",role="visible",kind="binary",question_id="v::binary",view_id="v",
                      pair_id="i",asked_id="v::binary")
        torch_rng = torch.Generator().manual_seed(73)
        x = lambda: torch.randn((576,3584),generator=torch_rng).bfloat16()
        self.arms = {k:x() for k in ("a","t","p","rt","rp")}
        self.cells = list(range(192))
        self.ref = x()
        self.pixel = torch.ones(1)
        self.image = tensor_digest(self.pixel)
        self.entry = dict(support="R1",ref="ref",ref_pixels=self.image,query_pixels=self.image,
            ref_z_sha=tensor_digest(self.ref),query_sha=tensor_digest(self.arms["a"]),row_sha="test")
        self.trial = dict(truth=[12],placebo=[13],support_id="ref",readable=self.cells)
        vals = {g.upper()+"v":float((self.arms[g][self.cells].float()-self.arms["r"+g][self.cells].float()).abs().mean())
                for g in "tp"}
        vals.update(Tn=.9,Pn=1.)
        z = w.v.responses(w.np.array([[[vals["Tv"],vals["Pv"]],[vals["Tn"],vals["Pn"]]]]))
        self.source = dict(model=self.model,support="R1",pair_id="i",tap="z",**vals,
                           **{k:float(z[k][0]) for k in ("delta","Zv","Zn")})
        self.study.values = w.index([self.source])
        self.lm = SimpleNamespace(prefix="q",template=lambda b:b,ids_for=lambda b,x:0,positions=lambda i,g:0)
        self.host = SimpleNamespace(lm=self.lm,device="cpu")
        self.decoder = lambda *args:dict(self.q,selection=args[3],input="ok",answer=dict(decode_ok=True,steps=2),
                    variant=args[4],support=args[5],seconds=0.)

    @staticmethod
    def pack(host,q,ids,pos,inp,info):
        return None,dict(info,template_sha256="0"*64,pos_sha256="1"*64,
                         endpoint=0,embeds_sha256=tensor_digest(inp[2]))

    def make(self):
        rows = []
        def put(key,row):
            rows.append(dict(row,key=list(key),status="passed"))
        vis = (None,[self.arms],dict(counts={"images":1}))
        ledger = Counter()
        with patch.object(worker.vision,"encode",return_value=vis),patch.object(worker,"packed_input",self.pack), \
             patch.object(worker,"answer_record",self.decoder):
            z = worker.question(self.host,self.model,[self.pixel],self.ref,[self.pixel],self.q,self.entry,
                                [self.trial],True,"fp",SimpleNamespace(add=ledger.update),
                                SimpleNamespace(put=put),self.study)
        return z,rows,ledger

    def run_check(self,z,rows):
        old = {}
        for row in rows:
            g = row["arm"]
            if row["variant"] in ("x","r"):
                sel = dict(row["selection"],query_cells=self.cells,ref_anchors=list(range(576)))
                endpoint = verify.targets(g)[row["variant"]]
                old[(self.model,"R1","v"),"u",endpoint] = dict(row,selection=sel)
        stream = BytesIO("".join(json.dumps(q)+"\n" for q in rows).encode())
        count = Counter(images=1)
        with patch.object(verify.iso,"packet",return_value=("ok","0"*64,"1"*64,0)), \
             patch.object(verify.gain,"decode",return_value={}):
            result = list(verify.check_rows(self.q,self.model,"R1",self.entry,self.trial,z,self.lm,old,
                                             True,stream,"fp",count,self.study))
        self.assertFalse(stream.read())
        self.assertEqual(len(result),12)
        self.assertTrue(all(row[3]["A"]>0 or row[1]=="x" for row in result))
        return count

    def test_real_operator_and_mocked_reader(self):
        z,rows,ledger = self.make()
        self.assertEqual(self.run_check(z,rows),ledger)
        self.assertEqual(ledger["replay"],4)
        self.assertEqual(ledger["new"],8)
        z["regions"]["p"]["links"]["b"]["selection"]["endpoint"]+=1
        with self.assertRaises(ValueError):
            self.run_check(z,rows)

    def test_dose_source(self):
        with self.assertRaises(ValueError):
            w.index([dict(self.source,delta=0.)])
        with self.assertRaises(ValueError):
            w.index([self.source,self.source])
        self.assertEqual(self.study.parameters(self.q,self.model,"R1","p")[1],self.source["Pv"])
        self.assertEqual(self.study.parameters(dict(self.q,role="normal"),self.model,"R1","p")[1],1.)


if __name__=="__main__":
    unittest.main()
