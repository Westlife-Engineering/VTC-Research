"""OZ side correspondence and accounting checks."""
import os
import unittest

import torch

from common import save
from qualitycue.layout import layouts
from qualitycue.prompts import prompts
from qualitycue.score import decode,pairs


class QualityCue(unittest.TestCase):
    def test_swap_preserves_content_coordinates(self):
        for y in (5,7,9):
            src = torch.arange(196).half()[:,None]
            arms = layouts("swap",((3,y),(11,y)),src)
            det,ref = arms["both"]
            for k in ("mean0","mean1","both"):
                v,idx = arms[k]
                w,j = arms["swap_"+k]
                self.assertTrue(torch.equal(idx,ref))
                self.assertTrue(torch.equal(v,w[j.argsort()]))
                self.assertTrue(torch.equal(idx,j.sort().values))
                self.assertEqual(int((idx!=j).sum()),8)
                if k.startswith("mean"):
                    x = 3 if k=="mean1" else 11
                    self.assertEqual(idx[(det!=v).flatten()].tolist(),[14*a+b for a in (y-1,y) for b in (x-1,x)])

    def test_no_leak(self):
        q = prompts()
        self.assertIn("Left label: compressed. Right label: original.",q["trust01"])
        self.assertIn("Right label: compressed. Left label: original.",q["trust10"])
        self.assertIn("Right label: 4 of 4. Left label: 1 of 4.",q["number11"])
        self.assertIn("less reliable",q["reverse11"])
        for s in ("1234","123.","one","12","1 2 3"):
            self.assertEqual(decode(dict(raw=s,stop="eos")),"")
        self.assertEqual(decode(dict(raw=" 123 ",stop="eos")),"123")
        self.assertEqual(decode(dict(raw="123",stop="cap")),"")

    def test_axes(self):
        def row(a,b):
            return {"0":0,"1":1,"neutral0":1,"trust00":a,"trust01":b}
        cue = pairs({(0,0):row(0,1),(0,1):row(0,1)},"trust",0,"all")
        vis = pairs({(0,0):row(0,0),(0,1):row(1,1)},"trust",0,"readable")
        self.assertEqual((cue["cue_follow"],cue["visual_follow"],cue["false_loss"]),(2,0,2))
        self.assertEqual((vis["cue_follow"],vis["visual_follow"],vis["false_loss"]),(0,2,0))


if __name__=="__main__":
    run = unittest.main(exit=False)
    if not run.result.wasSuccessful():
        raise SystemExit(1)
    if os.getenv("IED_OUT"):
        save("summary.json",dict(tests=run.result.testsRun))
