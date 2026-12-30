"""H2 CPU fixtures without checkpoint or data."""
import unittest

import torch

from e002 import inc_type_focus as worker, inc_type_focus_check as check


class TestTypeFocus(unittest.TestCase):
    def test_plans(self):
        cells = [0,12,288,300,1,13,289,301] + list(range(48,64))
        votes = ["lower-left","upper-right","upper-right","lower-left"]
        plan = worker.plan(cells,votes,"abc")
        self.assertEqual(plan["quadrant"],"lower-left")
        ids = plan["indices"]
        self.assertEqual([sorted(cells)[i] for i in ids["vote"]],[288,289])
        self.assertEqual([sorted(cells)[i] for i in ids["top"]],[0,12])
        self.assertEqual(len(ids["blind"]),2)
        self.assertEqual(ids["vote"],ids["shuffle"])
        self.assertTrue(set(ids["opposite"]).isdisjoint(ids["vote"]))

    def test_causal(self):
        q = torch.ones(2,110,3)
        p,leak = worker.weights(q,q,1.,105)
        self.assertEqual(float(leak),0.)
        for i in range(5):
            self.assertTrue(torch.allclose(p[:,i],torch.full((2,24),1/(106+i))))
        k = q.clone()
        k[:,-1] *= 100
        after,_ = worker.weights(q,k,1.,105)
        self.assertTrue(torch.equal(p[:,:-1],after[:,:-1]))
        self.assertFalse(torch.equal(p[:,-1],after[:,-1]))

    def test_intervention(self):
        generator = torch.Generator().manual_seed(17)
        q,k,v = [torch.randn(28,110,8,generator=generator).bfloat16() for _ in range(3)]
        out = torch.randn(110,28,8,generator=generator).bfloat16()
        for ids,arm in (([],"base"),(list(range(24)),"shuffle"),([0,7],"vote"),([0,7],"shuffle")):
            logs = []
            for layer in worker.LAYERS:
                after,log = worker.correction(q,k,v,out,.35,layer,ids,arm=="shuffle")
                logs.append(log)
            check.verify_trace(logs,ids,arm,110)
            self.assertEqual(torch.equal(after,out[105:]),len(ids) in (0,24))
            logs[0]["target"][1] += .01
            with self.assertRaises(ValueError):
                check.verify_trace(logs,ids,arm,110)

    def test_mass(self):
        p = torch.arange(1,25).reshape(1,1,24).float()/512
        vote,_ = worker.move(p,[0,7],False)
        self.assertAlmostEqual(float(vote.sum()),float(p.sum()))
        self.assertAlmostEqual(float(vote[0,0,0]/vote[0,0,1]),2.)
        shuffled,_ = worker.move(p,[0,7],True)
        self.assertTrue(torch.equal(shuffled[...,0],vote[...,3]))
        self.assertTrue(torch.equal(vote.sort().values,shuffled.sort().values))


if __name__=="__main__":
    unittest.main()
