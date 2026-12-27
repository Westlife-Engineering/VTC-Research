"""Synthetic-only checks. No private source metadata."""
import math
import unittest
from unittest.mock import patch
import numpy as np
from blind.export import pooled,distance
from blind.guard import PIN,selected,validate,check_panel,digest,checked,stable
from blind.launcher import answer,launch
from blind.worker import gate,decision,dec,SIZE


class Protocol(unittest.TestCase):
    def test_role(self):
        row = dict(product="tape",role="fit",cohort="expand",camera="C1",e003="train",width=1024,height=1024,
                   label=0,tiny=False,mask_pixels=0,official_pool="train")
        validate(row)
        for k,v in (("product","toy"),("role","cal"),("role","holdout"),("cohort","transfer"),
                    ("camera","C2"),("e003","confirmation"),("e003","bank"),("label",1)):
            with self.assertRaises(ValueError):
                validate({**row,k:v})

    def test_no_forbidden_decode(self):
        raw = b'bad "product": "tape", "role": "cal"\nbad "product": "toy", "role": "dev"\n'
        with patch.dict(PIN,{"extension":digest(raw)}):
            self.assertEqual(list(selected("extension",raw)),[])

    def test_cut_boundaries(self):
        for t in (-2.,0.,1.):
            for edge in (t-1.5,t+1.5):
                for x in (edge,math.nextafter(edge,math.inf),math.nextafter(edge,-math.inf)):
                    for y in (-10.,x,10.):
                        self.assertEqual(decision(x,y if gate(x,t) else None,t),dec(x,y)>t)
            self.assertFalse(gate(t-1.5,t))
            self.assertTrue(gate(t+1.5,t))

    def test_guard(self):
        data = stable(dict(x=1))+b"\n"
        self.assertEqual(checked(data,digest(data)),dict(x=1))
        with self.assertRaises(ValueError):
            checked(data+b" ",digest(data))
        bad = b'{"x":2,"x":1}\n'
        with self.assertRaises(ValueError):
            checked(bad,digest(bad))
        with self.assertRaises(ValueError):
            check_panel([])

    def test_lower_bound(self):
        a = np.zeros((1024,1024,3),np.uint8)
        b = a.copy()
        b[1::2]=20
        f = np.stack([pooled(x) for x in (a,b)])
        self.assertLess(distance(f)[0,1],np.sqrt((b.astype(float)**2).mean()))
        d = f-f.mean((1,2),keepdims=True)
        self.assertEqual(distance(d)[0,1],0.)

    def test_child(self):
        black = bytes(SIZE)
        with launch("adaptive") as proc:
            for _ in range(40):
                proc.stdin.write(black)
            self.assertEqual(answer(proc)["cuts"],[0.,0.])
            proc.stdin.write(black)
            self.assertEqual(answer(proc),dict(x=0.,y=0.,alert=False,call=True))
            proc.stdin.write(bytes([1])*SIZE)
            pred = answer(proc)
            self.assertTrue(pred["alert"])
            self.assertFalse(pred["call"])
            self.assertIsNone(pred["y"])
