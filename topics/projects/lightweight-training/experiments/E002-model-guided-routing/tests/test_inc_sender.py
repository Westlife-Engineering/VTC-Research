"""V1 worker/checker contract on CPU. No pretrained weights or project data."""
from collections import Counter
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from e002 import inc_sender as w, inc_sender_input as src, inc_sender_check as c
from e002.runlog import tensor_digest


class Allocation(unittest.TestCase):
    def pairs(self):
        return {i:dict(pair_id=i,product="item",camera="cam",visible=dict(group_id="v"+i,view_id=i+"v"),
                       normal=dict(group_id="n"+i,view_id=i+"n"),support=dict(R1="s",R2="t")) for i in "3421"}

    def test_assign(self):
        pairs = self.pairs()
        other = src.cycle(pairs)
        self.assertEqual(other,dict(zip("1234","2341")))
        p,q = pairs["4"],pairs["1"]
        self.assertEqual(src.receivers(p,q),dict(V="4v",N="4n",O="1n"))
        with self.assertRaises(ValueError):
            src.receivers(p,p)
        q["normal"]["group_id"] = p["normal"]["group_id"]
        with self.assertRaises(ValueError):
            src.receivers(p,q)

    def test_reject(self):
        pairs = self.pairs()
        pairs["3"]["support"]["R2"] = "extra"
        with self.assertRaises(ValueError):
            src.cycle(pairs)
        del pairs["3"]
        with self.assertRaises(ValueError):
            src.cycle(pairs)

    def test_exact_bounds_of_accounting_supplement(self):
        before = b"def table(): pass\ndef stage_rows(): return 'old'\ndef run(): pass\n"
        changed = before.replace(b"old",b"released")
        c.account_only(before,changed)
        for bad in (changed.replace(b"table",b"tables"), changed+b"# drift\n",b""):
            with self.assertRaises(ValueError):
                c.account_only(before,bad)

    def test_parent_requires_matching_raw_key_projection_and_status(self):
        content = dict.fromkeys(w.b8.KEEP, "record")
        sel = dict.fromkeys(w.data.FIELDS, "source")
        raw = dict(content,key=["ad","a","id"],support="R1",model="ad",variant="a",
                   selection=dict(sel,extra="preserved"),status="passed")
        parent = dict(content=content,selection=sel,source="isolate",key=raw["key"])
        entry = dict(parent=parent,model="ad",support="R1")
        with TemporaryDirectory() as path:
            f = Path(path)/"answers/isolate.jsonl"
            f.parent.mkdir()
            def bind(items):
                f.write_bytes(src.payload(items))
                d = {0:deepcopy(entry)}
                c.bind_parents(d,{str(f):c.digest(f)})
                return d[0]["parent"]["row"]
            self.assertEqual(bind([raw]),raw)
            for bad in ([],[raw,raw],[dict(raw,status="failed")],[dict(raw,variant="shift")],
                        [dict(raw,model="qwen")],[dict(raw,margin=1)],[dict(raw,selection=dict(sel,endpoint=2))]):
                with self.assertRaises(ValueError):
                    bind(bad)

    def test_arms(self):
        actual = [x for r in src.RECEIVERS for x in w.edits(r)]
        self.assertEqual(len(actual),39)
        self.assertEqual(set(actual),{(r,r,"a","a") for r in "VNO"}|
            {(r,d,g,k) for r in "VNO" for d in "VNO" if r!=d for g in "tp" for k in ("k","v","kv")})


def packet(host,q,ids,pos,inp,info):
    ref,ri,active,cells,_ = inp
    embeds = torch.cat([ref,active])
    pack = SimpleNamespace(embeds=embeds[None],ref_rows=ri,query_rows=torch.arange(len(active))+len(ref))
    return pack,dict(info,template_sha256="tmpl",pos_sha256="pos",endpoint=1,
                     embeds_sha256=tensor_digest(embeds))


def answer(lm,pack,q,sel,k,s):
    return dict(q,answer=dict(decode_ok=True,steps=2,top=([1,2],[4.,3.])),scores={"Yes":0,"No":-1},margin=1,
                selection=sel,support=s,input="packet",variant=k,seconds=1.)


class Flow(unittest.TestCase):
    def setUp(self):
        self.queries = torch.tensor([4,8,22,47])
        self.doc = "i","j","R2",True,dict(readable=self.queries.tolist()),dict(O="other"),tensor_digest(self.queries)
        self.q = {k:k for k in w.b8.KEEP}
        self.q.update(question_id="q",prefix="prefix",role="normal",view_id="other",pair_id="j",kind="binary",asked_id="q")
        self.lm = SimpleNamespace(prefix="prefix",template=lambda x:x,ids_for=lambda x,y:1,positions=lambda x,y:2)
        self.q["body"] = "test"
        self.host = SimpleNamespace(lm=self.lm,device="cpu",ids=lambda x:1,grid=lambda n:0)
        self.refs = {s:torch.full((576,2),i+20.) for i,s in enumerate(w.SUPPORTS)}
        self.tensors = {key:torch.full((576,2),float(j)) for j,key in enumerate(w.edits("O"))}
        # Identity in a non-natural arm. The next distinct intervention must still generate.
        self.tensors["O","N","p","kv"] = self.tensors["O","O","a","a"]
        self.stocks = {"O":self.tensors["O","O","a","a"]}
        self.trace = dict(supports={s:dict(ref="view"+s,z=tensor_digest(t)) for s,t in self.refs.items()},
                          stocks={},variants={})
        for key,t in self.tensors.items():
            out = dict(z=tensor_digest(t),u=tensor_digest(t[self.queries]))
            if key[0]==key[1]:
                self.trace["stocks"][key[0]] = out
            else:
                self.trace["variants"]["".join(key)] = out
        self.prior = {}
        for m in w.MODELS:
            for s,t in self.refs.items():
                inp = t,torch.arange(576),self.stocks["O"][self.queries],self.queries,{}
                info = dict(support=s,support_view_id="view"+s,row_hashes=w.inc_native.identity(inp))
                pack,sel = packet(self.host,self.q,1,2,inp,info)
                row = answer(self.lm,pack,self.q,sel,"a",s)
                parent = dict(selection=sel,content=json.loads(json.dumps({k:row[k] for k in w.b8.KEEP})),source="isolate",
                              row=json.loads(json.dumps(dict(row,status="passed"))))
                self.prior["i",m,s,"O"] = dict(vi=self.doc[-1],view_id="other",peer="j",anchor="R2",
                                                 parent=parent if s=="R2" else None)

    def make(self,first,m):
        rows = []
        def put(key,row):
            rows.append(dict(row,status="passed",key=list(key)))
        counts = Counter()
        with patch.object(w,"packed_input",packet), patch.object(w,"answer_record",answer):
            links = w.output(self.host,m,self.q,"O","i",self.refs,self.queries,self.stocks,self.tensors,
                          self.trace,self.prior,first,"fp",SimpleNamespace(add=counts.update),SimpleNamespace(put=put))
        return rows,dict(trace=self.trace,links=dict(O=links)),counts

    def verify(self,first,m,rows,certificate):
        stream = BytesIO(src.payload(rows))
        counts = Counter(tests=26)
        with patch.object(c.iso,"packet",return_value=("packet","tmpl","pos",1)), patch.object(c.gain,"decode",
                        side_effect=lambda row,q,lm:row["margin"] if row["variant"] and row["status"]=="passed" and row["selection"] else None):
            result = list(c.read_out(self.q,m,"O",self.doc,certificate,self.prior,self.lm,first,stream,"fp",counts))
        self.assertFalse(stream.read())
        self.assertEqual(len(result),26)
        self.assertTrue(all(row[-1]==1 for row in result))
        return counts

    def test_roundtrip(self):
        for m in w.MODELS:
            for first in (True,False):
                rows,z,cnt = self.make(first,m)
                self.assertEqual(self.verify(first,m,rows,z),cnt)
                self.assertEqual(cnt["alias"],2)
                self.assertEqual((cnt["replay"],cnt["reuse"]),(int(first),int(not first)))
                self.assertEqual(cnt["generations"],23+first)

    def test_corrupt(self):
        rows,z,cnt = self.make(True,"ad")
        for name in ("partition","pair_id","region","support"):
            bad = deepcopy(rows)
            bad[0][name] = "corrupt"
            with self.assertRaises(ValueError):
                self.verify(True,"ad",bad,z)
        cert = deepcopy(z)
        cert["links"]["O"]["ONpkv"]["results"]["R1"]["alias"] = None
        with self.assertRaises(ValueError):
            self.verify(True,"ad",rows,cert)
        cert = deepcopy(z)
        cert["links"]["O"]["OOaa"]["u"] = "0"*64
        with self.assertRaises(ValueError):
            self.verify(True,"ad",rows,cert)

    def test_top_scores_must_match(self):
        rec = self.prior["i","ad","R2","O"]["parent"]["content"]
        rec["answer"]["top"][1][1] += 1e-6
        with self.assertRaisesRegex(ValueError,"identity changed"):
            self.make(True,"ad")

    def test_unchanged_rows(self):
        self.trace["stocks"]["O"]["u"] = "corrupt"
        with self.assertRaises(ValueError):
            self.make(False,"ad")

    def test_previous_uses_all_inputs(self):
        self.prior["i","qwen","R2","O"]["parent"]["selection"]["pos_sha256"] = "other"
        with self.assertRaises(ValueError):
            self.make(False,"qwen")


if __name__=="__main__":
    unittest.main()
