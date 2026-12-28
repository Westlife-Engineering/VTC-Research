import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import torch

from lt.continuation import inputs, protocol, same


class Continuation(TestCase):
    def test_exact(self):
        a=dict(model=[(1,torch.tensor([1.,2.])),np.array([3,4])])
        b=dict(model=[(1,torch.tensor([1.,2.])),np.array([3,4])])
        self.assertTrue(same(a,b))
        b["model"][1][0]=7
        self.assertFalse(same(a,b))
        self.assertFalse(same(torch.tensor(1),torch.tensor(1.)))
        self.assertFalse(same([1],(1,)))

    def test_config(self):
        c=dict(k=64,lr=.0001,label="x",source_hash="abc")
        self.assertEqual(protocol(c),protocol(dict(c,resume="checkpoint",parents=["old"],source_hash="xyz")))
        self.assertNotEqual(protocol(c),protocol(dict(c,k=16)))
        self.assertNotEqual(protocol(c),protocol(dict(c,lr=.001)))

    def test_nonzero_prefix(self):
        stream=[dict(route="wide",k=16,qids=[str(i)]) for i in range(6)]
        c=dict(objects_per_step=2,ref_k=[16])
        with TemporaryDirectory() as tmp:
            d=Path(tmp)
            (d/"updates.jsonl").write_text('{"step":2,"ce":2.5}\n')
            with gzip.open(d/"inputs.jsonl.gz","wt") as f:
                for i in (2,3):
                    print(json.dumps(dict(stream[i],step=1,ce=[i],slots=[dict(idx=list(range(16)))]*2)),file=f)
            meta=inputs(d,c,stream,1,2)
            self.assertEqual(meta["routes"],{"wide":2})
            with self.assertRaises(ValueError):
                inputs(d,c,stream,0,2)
            with self.assertRaises(ValueError):
                inputs(d,c,stream[::-1],1,2)
            with self.assertRaises(ValueError):
                inputs(d,dict(c,ref_k=[8]),stream,1,2)
            (d/"updates.jsonl").write_text('{"step":2,"ce":3.5}\n')
            with self.assertRaises(ValueError):
                inputs(d,c,stream,1,2)
