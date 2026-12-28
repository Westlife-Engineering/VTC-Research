import unittest
from xml.etree import ElementTree as ET

from lt import carry_plot as cp


class BudgetFigure(unittest.TestCase):
    def setUp(self):
        self.effects,self.transitions=[],[]
        for a in cp.NETS:
            for m,t in cp.STEPS.items():
                common=dict(arch=a,mode=m,step=str(t),panel="pooled",metric="singles",subset="visible",n="192")
                self.effects.append(dict(**common,control="",effect="shift",products="24",draws="2000",
                                         delta="0.125",lo="-0.01",hi="0.16",net="24"))
                self.transitions.append(dict(**common,wide_64="40",wide_16="42",div_64="38",div_16="16"))

    def read(self):
        return cp.points(self.effects,self.transitions,cp.MODES)

    def test_counts(self):
        doc=ET.fromstring(cp.render(self.read()))
        self.assertEqual(len(doc.findall(".//{*}circle")),22)
        self.assertIn("40 → 42","".join(doc.itertext()))

    def test_paired_check(self):
        r=self.transitions.pop()
        with self.assertRaises(ValueError):
            self.read()
        self.transitions.append(dict(r,div_64="39"))
        with self.assertRaises(ValueError):
            self.read()
        self.transitions[-1]=r
        self.effects[-1]["lo"]="nan"
        with self.assertRaises(ValueError):
            self.read()
