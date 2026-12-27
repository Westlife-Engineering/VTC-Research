import unittest
import numpy as np

from common import save
from gaugeqa.panel import group
from gaugeqa.read import frame
from gaugeqa.score import outcomes, parse


class GaugeQA(unittest.TestCase):
    def test_gap(self):
        def tri(*widths):
            return [dict(id=str(i),category="product",defect="crack",width=336,height=336,
                         bounds=[10,20,10+w,50]) for i,w in enumerate(widths)]
        self.assertEqual(group(tri(100,20,60),0)["bars"],[40,80])
        self.assertIsNone(group(tri(100,20,60),1))
        self.assertIsNone(group(tri(24,32,96),0))
        self.assertIsNone(group(tri(100,120,175),0))

    def test_control(self):
        r = dict(bounds=[80,90,100,130],width=336,height=336)
        for turn,width,center in [(0,20,(118,110)),(1,40,(254,90))]:
            a = np.array(frame(r,turn,35,"blue"))
            b = np.array(frame(r,turn,91,"blue"))
            np.testing.assert_equal(a[:336],b[:336])
            self.assertEqual((a[364,:,0]==230).sum(),35)
            self.assertEqual((b[364,:,0]==230).sum(),91)
            y,x = np.nonzero(a[:,:,0]==0)
            self.assertEqual(len(x),width*14)
            self.assertEqual((x.mean()+.5,y.mean()+.5),center)

    def test_parse(self):
        for raw,y in ((" YES. ",1),("no",0),("No!",-1),("yes and no",-1),("",-1)):
            self.assertEqual(parse(dict(raw=raw,stop="eos")),y)
            self.assertEqual(parse(dict(raw=raw,stop="cap")),-1)

    def test_perfect_and_invalid(self):
        x = np.array([[[0,0],[1,0],[1,1]]])
        a = np.stack([x,1-x],axis=-1)
        s = outcomes(a,a)
        self.assertEqual(s["right"].sum(),12)
        self.assertTrue(s["all_six"].all() and s["joint_rank"].all())
        bad = a.copy()
        bad[0,1,0,0] = -1
        z = outcomes(bad,a)
        self.assertFalse(z["switch_bar"].any() or z["all_six"].any())
        self.assertEqual(z["switch_image"].sum(),1)
        self.assertTrue(z["joint_rank"].all())

    def test_shortcuts(self):
        for x,n,check in (([[0,0],[0,0],[1,1]],10,"switch_bar"),([[1,0]]*3,8,"switch_image")):
            t = np.array([x])
            a = np.stack([t,1-t],axis=-1)
            s = outcomes(a,a)
            self.assertEqual(s["right"].sum(),n)
            self.assertFalse(s[check].any() or s["joint_rank"].any() or s["all_six"].any())


if __name__=="__main__":
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(GaugeQA))
    save("summary.json",dict(n=result.testsRun,passed=result.wasSuccessful()))
    raise SystemExit(int(not result.wasSuccessful()))
