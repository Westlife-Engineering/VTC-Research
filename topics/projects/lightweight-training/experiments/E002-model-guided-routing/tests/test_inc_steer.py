"""C7 synthetic directions and arm interactions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from e002 import inc_steer as w,inc_steer_stats as stats
from e002.inc_account import table
from e002.inc_steer import op


class SharedRotation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gen = torch.Generator().manual_seed(897)
        cls.order = [24*(i//6)*4+(i%6)*4 for i in range(12)]
        cls.plan = op.layout(cls.order)
        cls.q,cls.r = [{k:torch.randn(576,op.D,generator=gen).bfloat16()
                        for k in ("t","rt","p","rp")} for _ in range(2)]
        cls.y = torch.randn(12,op.D,generator=gen).bfloat16()
        cls.packet = op.encode(cls.y,cls.q,cls.r,cls.plan)
        cls.z,cls.info = op.rotate(cls.packet)

    def test_files(self):
        self.assertTrue(all((w.EXP/k).is_file() for k in w.FILES))
        self.assertEqual(w.counts(self.plan)["replay_blocks"],364)
        self.assertEqual(len(w.ARMS),13)

    def test_selection(self):
        d = op.plan(torch.zeros(2,576))
        self.assertEqual(d["order"],list(range(12)))
        self.assertEqual(d["target"],[0,1])
        self.assertEqual(len(self.plan["readable"]),288)
        self.assertFalse(set(self.plan["core"])&set(self.plan["place"]))
        self.assertFalse(any(op.window(i) in d["core"]+d["place"] for i in d["readable"]))
        with self.assertRaises(ValueError):
            op.layout([1]*12)

    def test_exclusion(self):
        q = {k:x.clone() for k,x in self.q.items()}
        ignore = sorted(set(range(576))-set(self.plan["readable"]))
        q["rt"][ignore] = 77
        self.assertEqual(self.packet,op.encode(self.y,q,self.r,self.plan))
        q["rt"][self.plan["readable"][0]] = 77
        self.assertNotEqual(self.packet,op.encode(self.y,q,self.r,self.plan))

    def test_packet(self):
        y,mu = op.decode(self.packet)
        self.assertTrue(torch.equal(self.y,y))
        self.assertEqual(len(self.packet),op.BYTES)
        idx = self.plan["readable"]
        for k,m in zip(op.FAMILY,(self.q,self.r,self.q,self.r)):
            g = "t" if k in "qr" else "p"
            want = m["r"+g][idx].double().mean(0)-m[g][idx].double().mean(0)
            torch.testing.assert_close(mu[k],want)
        with self.assertRaises(ValueError):
            op.decode(self.packet[1:])

    def test_independent_projection(self):
        y,mu = op.decode(self.packet)
        raw = mu["q"]-mu["r"]
        z = y.double()
        residual = raw-z.T@torch.linalg.solve(z@z.T,z@raw)
        h = residual/residual.norm()
        for k,sign in (("s+",1),("s-",-1)):
            v = self.z[k].double()
            u = v/op.norm(v)
            self.assertAlmostEqual(float((u@h).mean()),sign*.124674733,3)
            self.assertLess(float((op.norm(v)/op.norm(z)-1).abs().max()),.005)
        self.assertTrue(torch.equal(self.z["a"],y))
        self.assertLess(self.info["orthogonality"],1.e-10)

    def test_gram(self):
        actual = []
        for k in w.ARMS[1:]:
            u = self.z[k].double()
            y = u/op.norm(u)
            actual.append(y@y.T)
        self.assertLess(float((torch.stack(actual)-actual[0]).abs().max()),.005)

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            op.rotate(op.encode(self.y,self.q,self.q,self.plan))
        with self.assertRaises(ValueError):
            op.rotate(op.encode(self.y[:1].expand_as(self.y),self.q,self.r,self.plan))

    def test_readout(self):
        import sys
        sys.path.insert(0,str(Path(__file__).parent))
        try:
            from test_inc_compete_stats import case
        finally:
            sys.path.pop(0)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"cases.csv"
            table(path,[dict(case(i,"y" if a=="q+" else "a",s),arm=a)
                        for s in ("R1","R2") for a in op.ARMS for i in range(360)])
            result = stats.analyze(path,draws=36)
        for z in result["decision"]:
            self.assertEqual(z["attributed"],int(z["arm"]=="q"))
        for z in result["interaction"]:
            if z["arm"]=="s" and z["reference"]=="q" and z["metric"]=="within_auc":
                self.assertEqual(z["value"],-.5)
