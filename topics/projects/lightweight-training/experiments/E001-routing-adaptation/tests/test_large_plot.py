import unittest
from xml.etree import ElementTree as ET
from lt import large_plot as lp


class TestLargePlot(unittest.TestCase):
    def setUp(self):
        self.train,self.val,self.chosen=[],[],[]
        for a in lp.NETS:
            for t in lp.STEPS:
                for m in (("new",) if t==672 else lp.ARMS):
                    r=dict(arch=a,mode=m,step=str(t),route="all",visible_singles="48")
                    self.train.append(dict(r,cohort="fixed192",n="192",visible="96",ce="0.8"))
                    self.val.append(dict(r,cohort="a6_select",n="576",visible="288",ce="0.9"))
            for m in lp.ARMS:
                self.chosen.append(dict(arch=a,mode=m,step="672"))

    def test_shared_and_tie(self):
        data,sel=lp.prepare(self.train,self.val,self.chosen)
        root=ET.fromstring(lp.render(data,sel))
        self.assertEqual(len(root.findall(".//{*}polyline")),18)
        self.assertEqual({len(v) for v in data.values()},{6})
        self.assertEqual(set(sel.values()),{672})

    def test_wrong_choice_or_group(self):
        self.chosen[1]["step"]="768"
        with self.assertRaisesRegex(ValueError,"selection"):
            lp.prepare(self.train,self.val,self.chosen)
        self.val[0]["cohort"]="a6_recheck"
        with self.assertRaisesRegex(ValueError,"panel"):
            lp.prepare(self.train,self.val,self.chosen)
