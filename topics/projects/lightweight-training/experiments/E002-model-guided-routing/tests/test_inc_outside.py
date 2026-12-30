import unittest
import numpy as np

from e002 import inc_outside as outside
from e002.inc_natural import score


class TestCorners(unittest.TestCase):
    def test_corner_coordinates(self):
        points=[i for i in range(576) if min(i//24,23-i//24)<4 and min(i%24,23-i%24)<4]
        self.assertEqual(np.flatnonzero(outside.CORNERS).tolist(),points)
        self.assertEqual(np.unique(outside.WINDOW,return_counts=True)[1].tolist(),[16]*36)

    def test_one_cell_guard(self):
        x=np.zeros((24,24))
        x[4,4]=1e-8
        safe,marked=outside.guarded(x)
        self.assertFalse(marked[outside.CORNERS].any())
        self.assertEqual(int(safe.sum()),512)
        self.assertFalse(safe[0])
        self.assertFalse(safe[7*24+7])
        self.assertTrue(safe[7*24+8])
        self.assertTrue(safe[575])
        x[5,5],x[4,4]=1,0
        self.assertTrue(outside.guarded(x)[0][outside.CORNERS].all())
        self.assertFalse(outside.guarded(np.ones_like(x))[0].any())

    def test_position_conditioned(self):
        obs=np.full((len(outside.NAMES),576),.25)
        obs[:,~outside.CORNERS]=3
        neg=np.stack([np.full_like(obs,a) for a in (0,.25,.75)])
        v,n,w=outside.match(obs,neg,outside.CORNERS)
        np.testing.assert_allclose(v,.25)
        np.testing.assert_allclose(n,1/3)
        np.testing.assert_allclose(w,.5)
        obs[:,0]=1.25
        v,n,w=outside.match(obs,neg,outside.CORNERS)
        np.testing.assert_allclose(v[::2],.25+1/64)
        np.testing.assert_allclose(v[1::2],.5)
        np.testing.assert_allclose(w,2/3)

    def test_eligibility(self):
        row=dict(region="corner",clear=0,bin="tiny",code="ZW",product="phone_battery")
        self.assertTrue(outside.include(row,"all"))
        self.assertFalse(outside.include(row,"no_qs"))
        self.assertTrue(outside.include(dict(row,region="clear_windows"),"no_qs"))
        self.assertFalse(outside.include(dict(row,clear=1),"no_phone"))

    def test_frozen(self):
        original=dict(m28=(1,5),m88=(-1,1),mfull=(1.,3.),g16=(3,6))
        stats={k:dict(mean=[1.,3.],sd=[2.,3.]) for k in ("f28","f88","ffull")}
        result=score(original,stats)
        self.assertEqual(result["f28"],(0.,3.))
        self.assertEqual(result["f88"],(-1.,1.))
        self.assertEqual(result["ffull"],(0.,2.))
        self.assertEqual(len(original),4)
