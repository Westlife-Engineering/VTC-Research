"""RC. Synthetic geometry and aliases checked on CPU under the experiment runner."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from common import save
from lightroute.changes import effect,factorial
from lightroute.routes import compress,layout
from lightroute.score import geometry


class Lighting(unittest.TestCase):
    def test_projection(self):
        idx = np.array([0,6,42,48])
        grid = np.zeros((28,28))
        grid[4*(idx//7)+1,4*(idx%7)+3] = 9.
        route = layout(grid.ravel())
        self.assertEqual(route["hot"],idx.tolist())
        v = torch.arange(196).reshape(196,1).half()
        plans = dict(own=route,cross=route,other=route)
        outputs = compress(v,plans)
        full,ix = outputs["own"]
        repeat,ix2 = outputs["repeat"]
        self.assertTrue(torch.equal(ix,ix2))
        self.assertEqual(len(ix.unique()),49)
        self.assertTrue(torch.equal(full,outputs["cross"][0]))
        self.assertEqual(int((full!=repeat).sum()),16)
        self.assertEqual(float(repeat[0]),7.5)
        self.assertEqual(float(full[0]),0.)

    def test_mask(self):
        with patch("lightroute.score.masks",return_value=np.array([0,1,2,3,4,5,6,7,8,27])):
            axis,h = geometry(dict(width=28,height=14,label=1))
            self.assertEqual(axis,[0,0])
            self.assertAlmostEqual(h[6],.1)
            self.assertAlmostEqual(h[0],.4)
            self.assertAlmostEqual(h.sum(),1.)

    def test_factorial(self):
        rows = []
        for rgb,light in enumerate(("regular","shift_2")):
            for plan in (0,1):
                arm = "own" if plan==rgb else "cross"
                for task,label in (("x",1),("D",1),("D",0)):
                    rows.append(dict(group=str(label),product="rice",task=task,light=light,
                                  arm=arm,y=1,label=label,diff=plan*2+rgb,choice=plan))
        for r in factorial(rows):
            self.assertEqual(r["layout_abs"],2.)
            self.assertEqual(r["light_abs"],1.)
            self.assertEqual(r["layout_only"],1)
            self.assertEqual(r["own_delta"],0.)

    def test_paired(self):
        rows = [dict(group="a",product="rice",task="x",light="regular",y=0,label=1,
                     arm=arm,ok=i,diff=1-2*i,choice=1-i) for i,arm in enumerate(("other","own"))]
        result = next(effect(rows,("regular","other"),("regular","own")))
        self.assertEqual(result["margin_delta"],2.)
        self.assertEqual(result["gain"],1)
        self.assertEqual(result["loss"],0)


if __name__=="__main__":
    suite = unittest.main(exit=False).result
    if not suite.wasSuccessful():
        raise SystemExit(1)
    save("summary.json",dict(passed=suite.testsRun))
