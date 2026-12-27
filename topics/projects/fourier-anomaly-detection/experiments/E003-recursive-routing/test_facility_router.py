"""Independent decision and endpoint checks with realistic grid dimensions."""
import copy
from types import SimpleNamespace
import unittest
import numpy as np
import torch

import facility_router as fr
from facility_verify import verify_trace


class Router(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(67)
        x=rng.normal(size=(576,16)).astype(np.float32)
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        cls.g=x@x.T
        cls.a=1.-rng.uniform(.3,.94,576).astype("f")
        cls.parts=fr.compute(cls.a,cls.g,oracle=True)

    def test_decisions(self):
        self.assertEqual(list(self.parts),fr.ARMS)
        for name,(o,t,v) in self.parts.items():
            self.assertEqual(len(o),192)
            verify_trace(o.tolist(),t,v,fr.MODES[name])
            bad=copy.deepcopy(t)
            bad["costs"][1]+=.001
            with self.assertRaises(AssertionError):
                verify_trace(o.tolist(),bad,v,fr.MODES[name])
            with self.assertRaises(AssertionError):
                fr.certify(self.a,fr.distance(self.g),o,bad)

    def test_no_normal(self):
        z=fr.compute(np.zeros_like(self.a),self.g)
        for name,(o,t,v) in self.parts.items():
            if name.endswith("_2"):
                np.testing.assert_array_equal(z[name][0],o)
                self.assertEqual(z[name][1]["costs"],t["costs"])
                self.assertEqual(0,z[name][2]["end_a"])
            else:
                self.assertEqual(0,z[name][1]["phi_final"])

    def test_worker_reuse(self):
        f=SimpleNamespace(a=torch.from_numpy(self.a),gram=self.g,p=SimpleNamespace(query=object()),bank=object())
        for name in fr.ARMS:
            o,v=fr.pick(f,name)
            self.assertEqual(v["action"],name)
            np.testing.assert_array_equal(o,self.parts[name][0])
            self.assertEqual(v["metrics"],self.parts[name][2])
        with self.assertRaises(ValueError):fr.pick(f,name,72)
        f.p.query=object()
        with self.assertRaises(AssertionError):fr.pick(f,name)


if __name__=="__main__":unittest.main()
