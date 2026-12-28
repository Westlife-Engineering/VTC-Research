"""Synthetic tests, without run or panel access."""
import unittest
from xml.etree import ElementTree as ET
from lt import expansion_plot as p


def sample():
    first=[]; aux=[]
    for i,m in enumerate(p.LABELS):
        for j,a in enumerate(p.NETS):
            kv=dict(arch=a,contrast=m+"_minus_replay",policy="576",draws="2000",
                    **{a+"_control_step":"576",a+"_arm_step":"576"})
            x=(i-4+j)*.012
            first.append(dict(**kv,metric="ce",subset="all",n=576,before=.9,after=.9+x,
                              delta=x,lo=x-.012,hi=x+.014,sim_lo=x-.041,sim_hi=x+.041))
            aux.append(dict(**kv,metric="singles",subset="visible",n=288,
                            before_count=75,after_count=70+i,up=i+8,down=13,delta=(i-5)/288))
    return first,aux,.041


class ExpansionPlot(unittest.TestCase):
    def test_twenty(self):
        root=ET.fromstring(p.render(p.values(*sample())))
        self.assertEqual(len(root.findall(".//{*}circle")),20)

    def test_duplicate(self):
        a,b,w=sample()
        with self.assertRaisesRegex(ValueError,"primary key"):
            p.values(a+a[:1],b,w)
        with self.assertRaisesRegex(ValueError,"coverage"):
            p.values(a[:-1],b,w)

    def test_matched_and_stopping(self):
        a,b,w=sample()
        a[1]["t320_control_step"]="672"
        with self.assertRaisesRegex(ValueError,"step"):
            p.values(a,b,w)
        a,b,w=sample()
        b[4]["down"]=1
        with self.assertRaisesRegex(ValueError,"answer changes"):
            p.values(a,b,w)

    def test_width(self):
        a,b,w=sample()
        with self.assertRaisesRegex(ValueError,"interval"):
            p.values(a,b,w+.001)

