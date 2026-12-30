import unittest
import numpy as np
from e002 import inc_gain_input as dose


class TestGain(unittest.TestCase):
    def test_pooled_moments(self):
        rng=np.random.default_rng(42)
        x=rng.integers(0,256,(672,672,3),dtype=np.uint8)
        raw=dose.tone.moments(x)[0]
        m,s=dose.pooled(raw)
        np.testing.assert_allclose(m,x.mean((0,1)),rtol=1e-12)
        np.testing.assert_allclose(s,x.std((0,1)),rtol=1e-11)

    def test_render_alpha(self):
        from unittest.mock import patch
        x=np.arange(672*672*3,dtype=np.uint8).reshape(672,672,3)
        with patch.object(dose.smooth,"pack",side_effect=lambda a,t:t[a[:,:,0],0]):
            _,u=dose.render(x,"0")
            _,d=dose.render(x,"1")
        np.testing.assert_allclose(u[:,0],np.arange(256))
        np.testing.assert_allclose(d-127.5,.9*(u-127.5))
        self.assertGreater(d.min(),0.)
        self.assertLess(d.max(),255.)

    def test_condition_sign(self):
        by={str(i):{"visible":{"view_id":"v"},"normal":{"view_id":"n"},
                   "support":{"R1":"r1","R2":"r2"}} for i in range(360)}
        raw=np.zeros((2,576,3))
        moments={(view,str(flag)):raw+flag/10 for view in ("v","n","r1","r2") for flag in (0,1)}
        ch=[dict(eligible=True,ok=False,ratio=.7,drift=.1)]+[dict(eligible=True,ok=True,ratio=.9,drift=0)]*19
        cert,rows,_=dose.check(by,moments,ch)
        self.assertTrue(cert["gate"])
        self.assertAlmostEqual(rows[0]["I_contrast"],.1,8)
        self.assertEqual(len(rows),1440)
        self.assertFalse(dose.check(by,moments,ch[:-1])[0]["gate"])
