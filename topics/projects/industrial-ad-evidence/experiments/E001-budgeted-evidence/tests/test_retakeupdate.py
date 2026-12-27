import unittest
import torch

from retakeupdate.panel import latest
from retakeupdate.read import layout, update
from retakeupdate.score import measure, parse


class TestRetakes(unittest.TestCase):
    def test_latest(self):
        self.assertEqual(latest(["003","416"],[1,0]),"016")
        self.assertEqual(latest(["416","003"],[0,1]),"013")
        self.assertEqual(latest(["003","416"],[1,1]),"4?6")

    def test_rows(self):
        _, slots = layout()
        x = torch.arange(49).half()[:,None]
        y = x+10
        z = update(x,y,slots,1,2)
        self.assertTrue(torch.equal(z["M"],x+5))
        self.assertTrue(torch.equal(z["L"],y))
        self.assertEqual((z["U"]!=y).nonzero().tolist(),[[slots[1],0]])
        self.assertEqual((z["K"]!=z["U"]).nonzero().tolist(),[[slots[2],0]])

    def test_exact(self):
        for text in ("01?", " 01? "):
            self.assertEqual(parse(dict(raw=text,stop="eos"),3),"01?")
        for text in ("1?", "01?.", "01？"):
            self.assertEqual(parse(dict(raw=text,stop="eos"),3),"---")
        self.assertEqual(parse(dict(raw="012", stop="cap"),3),"---")

    def test_stale(self):
        g = dict(goal="29?", masks=[2,2],role=[2,0,1],words=["213","293"],edit=1)
        stale = measure(g,"213")
        self.assertTrue(stale["stale"] and stale["filled"] and not stale["exact"])
        incomplete = measure(g,"2-?")
        self.assertTrue(incomplete["old"] and not incomplete["exact"] and not incomplete["valid"])
        self.assertEqual(measure(g,"???")["spurious"],2)
