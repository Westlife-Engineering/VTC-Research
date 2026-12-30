"""M6 synthetic CPU controls. No inference, data files or external model code."""
import unittest

import torch

from e002 import inc_amplify as m, inc_amplify_check as check


class TestAmplify(unittest.TestCase):
    def setUp(self):
        self.g = torch.Generator().manual_seed(4)
        self.cells = list(range(0, 576, 24))
        self.target = [j % 4 for j in range(24)]
        self.choices, self.donor = m.slots(self.cells, self.target, "test")

    def test_slot_frequency(self):
        self.assertEqual(sorted(self.donor), list(range(24)))
        self.assertEqual(self.choices["reverse"], self.target)
        self.assertEqual(self.choices["target"], self.target)
        self.assertEqual(sorted(self.choices["cycle"]), sorted(self.target))
        self.assertTrue(all(a != b for a,b in zip(self.target,self.choices["sibling"])))
        self.assertEqual(self.choices["cycle"], [self.target[j] for j in self.donor])
        self.assertEqual((self.choices,self.donor), m.slots(self.cells,self.target,"test"))
        order = sorted(range(24), key=lambda i:m.hkey(42, "M6-cycle", ["test",str(self.cells[i])]))
        self.assertEqual([self.donor[j] for j in order], order[5:]+order[:5])
        uniform,_ = m.slots(self.cells,[2]*24,"test")
        self.assertEqual(uniform["cycle"],uniform["target"])
        with self.assertRaises(AssertionError):
            m.slots([0]*24,self.target,"test")

    def test_leave_one_out(self):
        h = torch.eye(4,dtype=torch.bfloat16)[None].repeat(2,1,1)
        h[1,0] = 0
        x,valid = m.ablate(h)
        self.assertEqual(valid.tolist(),[True,False])
        for j in range(4):
            keep = [i for i in range(4) if i != j]
            self.assertTrue(torch.equal(x[0,j,keep],h[0,keep]))
            self.assertEqual(float(x[0,j,j,j]),0.)
            self.assertTrue(torch.allclose(x[0,j,j,keep].float(),torch.full((3,),3**-.5),atol=.003))
            self.assertTrue(torch.equal(x[1,j],h[1]))

    def sample(self):
        raw = torch.randn((24,128),generator=self.g).bfloat16()
        h = torch.randn((24,4,64),generator=self.g).bfloat16()
        leave,valid = m.ablate(h)
        y = (raw.float()[:,None]+.2*torch.randn((24,4,128),generator=self.g)).bfloat16()
        y[-1,1] = raw[-1]
        out, theta = m.rotate(raw,y,valid,self.choices)
        evidence = dict(h32=h, replaced=leave[:,range(4),range(4)], ablated=y, theta=theta,
                        outputs=torch.stack([out[a] for a in m.ARMS]))
        return raw,evidence

    def test_common_dose_and_sign(self):
        raw,ev = self.sample()
        rows = check.geometry(raw,ev,self.choices)
        self.assertEqual(len(rows),96)
        self.assertEqual(sum(x["zero"] for x in rows),4)
        self.assertEqual(sum(x["changed"] for x in rows),92)
        self.assertTrue(all(x["cos_target"] < -.99 for x in rows if x["arm"]=="reverse" and x["changed"]))
        self.assertTrue(all(torch.equal(v[-1],raw[-1]) for v in ev["outputs"]))
        self.assertLess(max(x["angle_gap"] for x in rows), .005)
        self.assertEqual(float(ev["theta"][-1]),0.)
        for j,w in enumerate(self.target[:-1]):
            d = raw[j].float()-ev["ablated"][j,w].float()
            self.assertGreater(float(d @ (ev["outputs"][0,j].float()-raw[j].float())),0.)

    def test_tamper_rejected(self):
        for key in ("theta","replaced","outputs"):
            raw,ev = self.sample()
            ev[key][0] = 0
            with self.assertRaises(AssertionError):
                check.geometry(raw,ev,self.choices)

    def test_gpu_proof_does_not_override_bounds(self):
        from e002.runlog import tensor_digest
        raw,ev = self.sample()
        def witness():
            return dict(tensors={k:tensor_digest(v) for k,v in ev.items()})
        good = witness()
        check.geometry(raw,ev,self.choices,good)
        self.assertEqual(good["elements"],0)
        y = ev["replaced"]
        y[0,0,0] = torch.nextafter(y[0,0,0],torch.zeros_like(y[0,0,0]))
        with self.assertRaises(AssertionError):
            check.geometry(raw,ev,self.choices,good)
        with self.assertRaises(AssertionError):
            check.geometry(raw,ev,self.choices,witness())
        y[0] = 0
        with self.assertRaises(AssertionError):
            check.geometry(raw,ev,self.choices,witness())

    def test_positions(self):
        cells = torch.tensor(self.cells)
        anchors,pos = check.positions(cells,144)
        self.assertEqual(pos.shape,(3,1,144))
        self.assertEqual(anchors.tolist(),[i*24+j for i in range(0,24,3) for j in range(0,24,3)])
        self.assertEqual(pos[:,0,81].tolist(),[41]*3)
        self.assertEqual(pos[:,0,104].tolist(),[41,64,41])
        self.assertEqual(pos[:,0,-1].tolist(),[103]*3)


if __name__ == "__main__":
    unittest.main()
