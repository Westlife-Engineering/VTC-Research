"""PD00. Synthetic checks for oriented effects, leakage and exact matched quotas."""
import unittest
import numpy as np
from contextinteraction.effects import center, components, features, seam, weights


class TestEffects(unittest.TestCase):
    def test_sign(self):
        r, left, right, interaction = center(np.arange(12).reshape(4,3)**2)
        q, a, b = r+left+right, r+left, r+right
        np.testing.assert_allclose(components(q,r,a,b), [r*0,left,right], atol=1e-10)
        e, l, o = components(q+interaction,r,a,b)
        np.testing.assert_allclose(e,-interaction)
        np.testing.assert_allclose(l+o,q+interaction-r)
        np.testing.assert_allclose(components(q+interaction,r,b,a),[e,o,l])

    def test_no_answer(self):
        vals = np.arange(15).reshape(5,3)**2
        x = features(*center(vals),edges=7)
        y = features(*center(vals[:,::-1]+np.arange(5)[:,None]),edges=7)
        np.testing.assert_allclose(list(x.values()), list(y.values()))

    def test_quota(self):
        w = weights([3,2,2,0,9,0,1],list("aaaabcc"))
        np.testing.assert_allclose(w,[1,.5,.5,0,.5,0,1])
        np.testing.assert_allclose(weights([1,1,1,1],list("aaaa")),.5)
        self.assertEqual(seam(np.eye(3)),8)


if __name__=="__main__":
    from common import save
    from scorecard import parents
    unittest.main(exit=False).result.wasSuccessful() or exit(1)
    save("summary.json", dict(inputs=parents(), tests=3))
