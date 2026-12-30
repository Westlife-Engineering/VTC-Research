import unittest
import numpy as np

from e002 import inc_text_estimate as m


class TextEffects(unittest.TestCase):
    def test_additive(self):
        arms={k:sum(x*int(bit) for x,bit in zip((1.,2.,-4.),k)) for k in m.ARMS}
        values=m.effects(arms)
        self.assertEqual(values["all"],-1.)
        for i,name in enumerate(m.GROUPS):
            for z in ("","_only","_drop"):
                self.assertEqual(values[name+z],(1.,2.,-4.)[i])
        self.assertEqual(m.interactions(arms),dict(stem_menu=0.,menu_tail=0.,stem_tail=0.,stem_menu_tail=0.))

    def test_requires_all(self):
        arms={k:float(k=="111") for k in m.ARMS}
        values=m.effects(arms)
        self.assertEqual(values["menu"],.25)
        self.assertEqual(values["menu_only"],0.)
        self.assertEqual(values["menu_drop"],1.)
        self.assertEqual(values["stem_menu"],.5)
        self.assertEqual(values["stem_menu_tail"],1.)
        self.assertEqual(len(list(m.switches())),12)

    def test_any_reader_suffices(self):
        arms={k:float(k!="000") for k in m.ARMS}
        values=m.effects(arms)
        self.assertEqual(values["menu_only"],1.)
        self.assertEqual(values["menu_drop"],0.)
        self.assertEqual(values["menu"],.25)

    def test_integer_mask_rejected(self):
        with self.assertRaises(AssertionError):
            m.compare({},np.array([1,0,1]),{},(),["a","b"],np.array([0,1]),np.ones(2),{})
