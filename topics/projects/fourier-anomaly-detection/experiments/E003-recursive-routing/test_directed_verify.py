"""Synthetic R105 receipt checks. No run files or data are required."""
import base64
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import directed_verify as dv


def fixture():
    x=np.arange(576,dtype="<f4")
    encode=lambda a:base64.b64encode(a.tobytes()).decode("ascii")
    return dict(id="img",pre_hash="1"*64,ref_hash="2"*64,cache_sha="3"*64,
                probe=dict(signed=encode(x),mass=encode(x/np.float32(100000))),
                stats=dict(audited=True),full=[0.,-1.,-1.])


class DirectedReceipt(unittest.TestCase):
    def test_complete_probe(self):
        a=fixture()
        b=dict(a,stats=dict(audited=False),full=None)
        self.assertEqual(dv.repeat_signature(a),dv.repeat_signature(b))
        for key in ("pre_hash","ref_hash","cache_sha","signed","mass"):
            bad=deepcopy(b)
            if key in a["probe"]:
                x=dv.decode(a["probe"][key]).copy()
                x[100]=np.nextafter(x[100],np.float32(1))
                bad["probe"][key]=base64.b64encode(x.tobytes()).decode("ascii")
                self.assertEqual(dv.expected(a["probe"]),dv.expected(bad["probe"]))
            else:
                bad[key]="4"*64
            self.assertNotEqual(dv.repeat_signature(a),dv.repeat_signature(bad))

    def test_signed_sibling(self):
        root=Path("previous")
        folder=root/"attempt-001/shard-00"
        path=folder/"predictions.jsonl"
        proof=folder/"evidence.jsonl"
        done=folder/"done.json"
        logs={str(done.relative_to(root)):"stamp"}
        record=fixture()
        hashes={proof:"signed",done:"stamp"}
        receipt=dict(run_id=root.name,audit=True,refs=record["ref_hash"],images=1,
                     id_hash=dv.digest(["img"]),files={str(path):{},str(proof):dict(bytes=5,sha256="signed")})
        def read(p):
            self.assertEqual(p,proof)
            return [record]
        with patch.object(dv,"get",return_value=receipt),patch.object(dv,"sha",side_effect=hashes.get), \
             patch.object(Path,"stat",return_value=SimpleNamespace(st_size=5)):
            self.assertEqual(dv.prior_shard(root,path,logs,read),{"img":dv.repeat_signature(record)})
            for file in (proof,done):
                with patch.dict(hashes,{file:"tampered"}):
                    self.assertRaises(AssertionError,dv.prior_shard,root,path,logs,read)
            for change in (dict(audit=False),dict(files={str(path):{}}),dict(id_hash="wrong"),
                           dict(refs="wrong"),dict(run_id="elsewhere")):
                with patch.dict(receipt,change):
                    self.assertRaises(AssertionError,dv.prior_shard,root,path,logs,read)
            self.assertRaises(AssertionError,dv.prior_shard,root,path,logs,lambda p:[record,record])

    def test_fixed_geometry(self):
        self.assertEqual(dv.grid(48),[24*y+x for y in (6,18) for x in range(24)])
        for k,extra in ((123,{3,11,19}),(124,{2,8,14,20})):
            want=[]
            for y in range(24):
                cols=(2,6,10,14,18,22) if y in extra else (2,7,12,16,21)
                want.extend(24*y+x for x in cols)
            self.assertEqual(dv.grid(k),want)
