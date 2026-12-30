"""K1 CPU invariants. No weights, X evidence or accelerator needed."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from e002 import inc_rank, inc_semtrace as w, inc_semtrace_check as check
from e002.cohort import view_key
from e002.records import Store
from e002.runlog import tensor_digest


class Block(torch.nn.Module):
    def forward(self, x):
        return (x+1,)


def decoder():
    return SimpleNamespace(layers=[Block() for _ in range(28)],norm=torch.nn.Identity())


def row():
    fields = {k:k for k in w.IDENTITY}
    fields.update(asked_id="q",body_sha256="b",variant="base",support="R1",selection={},input={},
                  scores={k:i*.25 for i,k in enumerate("ABCDEFGHI")},margin=.25,
                  answer=dict(first_token=32,library_token=33,bf16_tie=True,first_in_candidates=True,
                              top=([33,32,35,36,41],[5.,5.,4.,3.,2.]),steps=1,ids=[32]))
    return fields


def fake_values():
    values = {}
    for key,width in check.DIMS.items():
        x = torch.zeros(width)
        x[0] = 0. if key.endswith(".delta") else 1.
        values[key] = x
    return values


class K1(unittest.TestCase):
    def test_unit_then_average_then_unit(self):
        # Unequal subcell amplitudes and orthogonal grid cells detect any
        # normalization after the 24-cell mean or before subcell averaging.
        subcells = torch.tensor([[9.,0.],[1.,0.],[0.,1.],[0.,1.]]).repeat(576,1,1)
        ideal = torch.tensor([.5,.5]).sqrt().expand(576,-1)
        torch.testing.assert_close(w.cells(subcells.bfloat16()),ideal)
        q = torch.tensor([[0.,4.]]).repeat(576,1)
        q[:12] = torch.tensor([2.,0.])
        r = torch.tensor([[1.,0.]]).repeat(576,1)
        values = w.reduce_grid(r,q,list(range(24)))
        expected = dict(sel=[.5,.5],ref=[1.,0.],delta=[-.5,.5],rest=[0.,1.],
                        all=[12/576,564/576],grid=[0.,1.])
        for k,v in expected.items():
            torch.testing.assert_close(values[k],torch.tensor(v))
        for cells in (list(range(23)), [0]*24,list(range(24))[::-1],list(range(23))+[576]):
            with self.assertRaises(ValueError):
                w.reduce_grid(r,q,cells)

    def test_j2_positions(self):
        x = dict(dev=torch.zeros(len(inc_rank.TAPS),576),z=torch.zeros(576,2))
        self.assertEqual(w.GRID24,inc_rank.choose("grid24",x,"").tolist())
        self.assertEqual(len(check.DIMS),62)

    def test_observe_outputs_and_remove_hooks(self):
        loc = dict(query=list(range(24)),sep=24,stem=26,pred=40)
        text = decoder()
        pack = SimpleNamespace(embeds=torch.arange(41,dtype=torch.bfloat16).view(1,41,1))
        x = pack.embeds
        with w.capture(text,pack,loc) as taps:
            for block in text.layers:
                x = block(x)[0]
            self.assertIs(text.norm(x),x)
        for k in w.LAYERS:
            self.assertEqual(taps[k].flatten().tolist(),[r+k for r in [*range(24),24,26,40]])
        with self.assertRaises(ValueError):
            with w.capture(text,pack,loc):
                for block in text.layers:
                    x = block(x)[0]
                text.norm(x+1)
        self.assertFalse(text.norm._forward_pre_hooks)
        self.assertTrue(all(not b._forward_hooks for b in text.layers))

    def test_j8_full_first_step(self):
        orig = row()
        old = w.first(orig)
        orig["answer"]["ids"].append(123)
        self.assertEqual(old,w.first(orig))
        for field,change in (("scores",dict(orig["scores"],H=0.004)), ("margin",.26)):
            self.assertNotEqual(old,w.first(dict(orig,**{field:change})))
        for k,v in [("first_token",33),("library_token",32),("bf16_tie",False),("top",([],[]))]:
            self.assertNotEqual(old,w.first(dict(orig,answer=dict(orig["answer"],**{k:v}))))

    def test_menu_prefill(self):
        loc = dict(query=list(range(24)),sep=24,stem=26,pred=40)
        text = decoder()
        x = torch.cat([torch.arange(41).view(-1,1),torch.ones(41,1)],dim=1)
        pack = SimpleNamespace(embeds=x.bfloat16()[None])
        host = SimpleNamespace(lm=SimpleNamespace(text=text,positions=lambda *_:None),
                               ids=lambda _:None,grid=lambda _:None)
        def prefill(lm,packed,q,sel,menu,support):
            self.assertEqual(q["max_new_tokens"],1)
            h = packed.embeds
            for block in lm.text.layers:
                h = block(h)[0]
            lm.text.norm(h)
            return row()
        parent = w.first(row())
        with patch.object(w,"packed_input",return_value=(pack,{})), patch.object(w,"locations",return_value=loc), \
             patch.object(w,"answer_record",side_effect=prefill):
            def replay():
                return w.language(host,dict(body="text"),"base",(parent,{}),None,dict(comparison="off"))
            vectors,proof = replay()
            self.assertEqual(proof["replay"],parent)
            self.assertEqual(len(vectors),16)
            for k in w.LAYERS:
                expected = torch.nn.functional.normalize(x+k)
                for v,y in zip(w.TEXT_VIEWS,(expected[:24].mean(0),expected[24],expected[26],expected[40])):
                    torch.testing.assert_close(vectors[f"L{k:02}.base.{v}"],y)
            parent["scores"]["F"] += .000001
            with self.assertRaisesRegex(ValueError,"prefill mismatch"):
                replay()

    def test_file_hashes_resume_and_storage(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            key = "q"
            path = folder/(view_key(key)+".pt")
            values = fake_values()
            # A large buffer behind a tiny view must not be serialized.
            values["L07.base.sep"] = values["L07.base.sep"].repeat(100,1)[-1]
            record = w.write_vectors(path,values)
            stored = check.read_vectors(folder,key,record)
            self.assertEqual(stored["L07.base.sep"].untyped_storage().nbytes(),3584*4)
            store = Store(folder/"records.jsonl")
            store.put((key,),dict(fingerprint="fp",vectors=record))
            w.existing(store,[key],"fp")
            for view,fp in (("r","fp"),(key,"fake")):
                with self.assertRaises(ValueError):
                    w.existing(store,[view],fp)
            with path.open("ab") as f:
                f.write(b"tamper")
            with self.assertRaises(ValueError):
                w.existing(store,[key],"fp")
            with self.assertRaises(ValueError):
                check.read_vectors(folder,key,record)

    def test_vectors_and_contrasts(self):
        values = fake_values()
        hashes = {k:tensor_digest(v) for k,v in values.items()}
        check.validate_vectors(values,hashes)
        for k in ("H24.delta","Z.rest","L14.shift.stem","L07.base.sep"):
            v = torch.full_like(values[k],0.)
            if k=="H24.delta":
                v[1] = 1.
            changed = {**values,k:v}
            with self.assertRaises(ValueError):
                check.validate_vectors(changed,{**hashes,k:tensor_digest(v)})
        with self.assertRaises(ValueError):
            check.validate_vectors(values,{**hashes,"L21.base.pred":"0"*64})


if __name__=="__main__":
    unittest.main()
