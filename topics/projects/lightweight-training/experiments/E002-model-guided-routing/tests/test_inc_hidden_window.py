"""C9. One image at a time. No selection on a negative outcome."""
import unittest

import numpy as np

from e002 import inc_hidden_window as w


class Hidden(unittest.TestCase):
    def test_same_scale(self):
        sides = np.array([[1.,-2.],[0.,1.],[-.1,.5],[0.,0.]])
        x = w.score(sides)
        self.assertEqual(x.shape,(4,len(w.METRICS)))
        np.testing.assert_array_equal(x[:,2],[1.,-.5,-1.,0.])
        np.testing.assert_array_equal(x[1],[.5,1.,-.5,0.,1.,1.,0.,0.,0.])
        np.testing.assert_array_equal(w.score(np.exp(sides)-1.),x)
        with self.assertRaises(ValueError):
            w.score(np.full((4,2),np.nan))

    def test_blocking(self):
        z = {("p","x"):(12.,.5,1,0),("t","x"):(1.,2.,0,1),
             ("p","r"):(6.,2.,1,1),("t","r"):(6.,2.1,1,1)}
        diff = w.image_diffs(z)
        np.testing.assert_allclose(diff["x"],[11.,-1.5])
        np.testing.assert_allclose(diff["L"],[11.,-1.4])
        np.testing.assert_allclose(diff["yes"],[1.,-1.])

    def test_sharing(self):
        pairs,raw,native = {},{},{}
        for j in range(8):
            i = str(j)
            pairs[i] = dict(product=i,bin="tiny",code="QS",same_p=j%2)
            for s in w.d.SUPPORTS:
                for k in w.BASIC:
                    for suffix in ("","_max"):
                        native[i,s,k+suffix] = [j-3,1.]
            for m in w.d.MODELS:
                for f in w.d.FLOWS:
                    for g in w.d.REGIONS:
                        for a in w.d.ARMS:
                            effect = int(m=="ad" and f[0] in "ac" and g=="p" and a=="x")
                            raw[i,m,g,a,f] = (effect,-effect,effect,0)
        tabs = w.summarize(pairs,raw,native,40)
        self.assertEqual(tabs["decision"][0]["Q"],1)
        self.assertEqual(tabs["decision"][0]["B"],0)
        self.assertEqual(tabs["decision"][0]["investigate"],1)
        self.assertEqual(tabs["decision"][1]["source"],0)
        self.assertEqual(tabs["repeat"][0]["n22"],8)
        self.assertEqual(tabs["repeat"][1]["n00"],8)
        self.assertEqual(tabs["switch"][0]["n02"],3)
        self.assertEqual(tabs["switch"][0]["n12"],1)
        for row in tabs["main"]:
            if row["stratum"]=="miss":
                self.assertEqual(row["n"],4)
            if row["model"]=="ad-qwen" and row["reader"]=="x" and row["contrast"]=="Q" and row["metric"]=="H":
                self.assertEqual(row["value"],1.)


if __name__=="__main__":
    unittest.main()
