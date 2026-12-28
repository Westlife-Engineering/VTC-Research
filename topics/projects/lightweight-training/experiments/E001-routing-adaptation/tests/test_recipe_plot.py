import unittest
from xml.etree import ElementTree as ET
from lt import recipe_plot as plot


class Plot(unittest.TestCase):
    def setUp(self):
        self.table=[
            dict(panel="pooled",metric="singles",subset="visible",effect="gap",reference="",
                 policy=m,mode=m,arch=a,k=str(k),n="192",draws="2000",step="384",products="24",
                 before="0.25",after="0.375",delta="0.125",lo="-0.05",hi="0.2")
            for a in plot.NETS for k in [16,64] for m in plot.MODES]

    def test_render(self):
        s=plot.render(plot.subset(self.table))
        ET.fromstring(s)
        self.assertEqual(s.count("<circle "),24)
        self.assertIn("+12.5",s)

    def test_protocols(self):
        for t in (self.table[:-1],self.table+[self.table[0]],self.table[1:]+[dict(self.table[0],step="192")],
                  self.table[1:]+[dict(self.table[0],delta="0.01")]):
            with self.assertRaises(ValueError):
                plot.subset(t)

