"""A6. Exercise holdout boundaries and independently replay the menu CE."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from lt import fit_probe as p


def rows():
    result = []
    for i in range(12):
        qs = {f:dict(letters=list("ABCDEFGHI"[:n]), prompt=f+" test", question_id=f+str(i),
                option_ids={j:str(j) for j in range(n)}, target=i%n)
              for f,n in zip(p.SINGLES,(2,9,5))}
        result.append(dict(group_id=str(i),object_id=str(i),view_id=str(i),role="train",
                           support_role="train",support_group_ids=["x"],support_view_ids=["xv"],
                           visibility=("normal","visible","visible","invisible")[i//3], questions=qs))
    return result


class Stub:
    hits = writes = 0
    model = torch.nn.Linear(1,1)
    text = SimpleNamespace(tok=SimpleNamespace(decode=lambda ids:"A"))

    def images(self, row, support, must_hit):
        assert must_hit and support == [0]
        self.hits += 2

    def pack(self, slots, q, m):
        return (list(range(82)),torch.zeros((3,82)),list(range(len(q["letters"]))),[(0,16),(17,81)])

    def logits(self,batch):
        return -torch.arange(10).expand(len(batch),-1).float()


class FitProbe(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        lock = patch.object(p,"ROOT",self.root)
        lock.start()
        self.addCleanup(lock.stop)
        size = patch.object(p,"SIZE",12)
        size.start()
        self.addCleanup(size.stop)
        hashes = patch.dict(p.LOCK,{"a6_select":"b","a6_recheck":"b"})
        hashes.start()
        self.addCleanup(hashes.stop)
        parent = self.root/"runs"/"t"
        parent.mkdir(parents=True)
        d = self.root/"scores"/"decision"
        d.mkdir(parents=True)
        c = p.plan("recheck","m128","original",192)
        (d/"choices.json").write_text(json.dumps(dict(version=p.VERSION,
                    evaluations={c["label"]:"a"},recheck="b")))
        c.update(action="eval", fields=list(p.SINGLES),micro_eval=3,routes=list(p.ROUTES),
                 k=64,side=448,taps=[16],ref_k=[16],slots=[0],seed=42,require_cache=True,
                 deterministic=True,start=0,stop=None,stride=1,fit_count=12,fit_sha256="b",
                 manifests={str(self.root/"manifests"/"a6_recheck.jsonl"):"b"},parents=["t"],
                 init=str(parent/"step-00192.pt"),init_sha256="a",fit_choice=str(d/"choices.json"),
                 fit_choice_sha256=p.digest(d/"choices.json"),soft_limit=1580)
        (parent/"config.json").write_text(json.dumps(dict(c,action="train",label=c["fit_owner"],
                                                     objects_per_step=8,lr=.0001)))
        self.c = c

    def test_owner(self):
        for arch in p.ARCHES:
            self.assertEqual(p.source(arch,"shared",96),"A1-"+arch)
            for phase in ("original","repeat"):
                for step in p.LATE:
                    name = p.source(arch,phase,step)
                    self.assertEqual(name,"A2-"+phase if arch=="m512" else f"A6-{phase}-{arch}")
        for phase,step in (("shared",192),("repeat",96),("fresh",384),("original",48)):
            with self.assertRaises(ValueError):
                p.source("m512",phase,step)

    def test_recheck_lock(self):
        self.assertEqual(p.check_lock(self.c,rows()),[("a6_recheck",i) for i in range(12)])
        for key,value in (("panels",["warm"]),("fit_choice_sha256","c"),("init_sha256","c"),
                          ("routes",["global","pool","div"]),("k",16),("fields",["vis"]),
                          ("fit_phase","repeat"),("fit_step",384),("fit_count",36),
                          ("start",1),("feature","map"),("deterministic",False)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                p.check_lock(dict(self.c,**{key:value}),rows())

    def test_holdout(self):
        for k,v in (("group_id","4"),("support_group_ids",["3"]),("role","design"),
                    ("visibility","invisible")):
            r = rows()
            r[0][k] = v
            with self.assertRaises(ValueError):
                p.check_lock(self.c,r)

    def test_select_manifest_order(self):
        c = deepcopy(self.c)
        del c["fit_choice"], c["fit_choice_sha256"]
        c.update(p.plan("select","m128","original",192))
        raw = rows()
        train = [dict(r,group_id="t"+r["group_id"]) for r in raw]
        with patch.dict(p.DATA,{"a2_original_3072":(12,"train")}):
            for order in (c["panels"],c["panels"][::-1]):
                c["manifests"] = {str(self.root/"manifests"/(x+".jsonl")):
                                  "b" if x=="a6_select" else "train" for x in order}
                r = [v for x in order for v in (raw if x=="a6_select" else train)]
                self.assertEqual(p.check_lock(c,r),[(x,i) for x in order for i in range(12)])

    def test_three_question_replay(self):
        slots = [dict(z=torch.arange(n),idx=torch.arange(n),meta={},sources=[]) for n in (16,64)]
        host = Stub()
        with patch.object(p,"inputs",return_value=slots),patch.object(p,"model_hash",return_value="f"), \
             patch.object(p,"frozen_init",return_value=host.model):
            result = p.evaluate(host,rows(),self.c,self.root,p.time.monotonic())
        self.assertEqual(result["predictions"],36)
        data=[json.loads(x) for x in (self.root/"pred.jsonl").read_text().splitlines()]
        for j,r in enumerate(data):
            self.assertEqual(r["route"],p.ROUTES[j//3%3])
            self.assertEqual(r["field"],p.SINGLES[j%3])
            self.assertEqual(r["index"],j//3)
            self.assertEqual(r["kq"],64)
            self.assertEqual(r["kr"],[16])
            expected=torch.logsumexp(torch.tensor(r["logits"],dtype=torch.float64),0)-r["logits"][r["target"]]
            self.assertAlmostEqual(r["ce"],expected.item(),places=6)
        with gzip.open(self.root/"layouts.jsonl.gz") as f:
            self.assertEqual(len(list(f)),12)
        self.assertTrue(result["complete"])

