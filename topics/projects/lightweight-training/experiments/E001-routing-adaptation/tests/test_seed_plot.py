"""Synthetic data only. No split reads."""
import unittest
from itertools import product
import xml.etree.ElementTree as ET

from lt import seed_plot as p


def sample():
    data=[]; norms=[]; checks=[]
    for a,m,s,t in product(p.NETS,p.MODE,p.SEEDS,p.TIMES):
        head=dict(arch=a,mode=m,seed=s)
        i=t/96-1
        data.append(dict(head,step=t,selected=int(t==192),first192_ce=1.-i*.1,
                         ce=1.+i*(.04 if m=="repeat" else -.03)))
        norms.append(dict(head,end=t,rms=2.+i*(.5 if m=="repeat" else .1)))
        if t==96:
            for rule in ("384","chosen"):
                checks.append(dict(head,policy=rule,metric="ce",value=.97))
                if s==42:
                    checks.append(dict(head,policy=rule,metric="ce",value=1.,seed="mean"))
    return data,norms,checks


class Figure(unittest.TestCase):
    def test_render(self):
        g,n,c=sample()
        root=ET.fromstring(p.render(p.values(g,n),p.checks(c)))
        self.assertIn("Recheck CE","".join(root.itertext()))
        self.assertEqual(len(root.findall(".//{*}polygon")),18)
        self.assertNotIn("Recheck CE",p.render(p.values(g,n),{}))

    def test_fail(self):
        g,n,c=sample()
        for first,second in ((g[:-1],n),(g,n+[n[-1]])):
            with self.assertRaises(ValueError):
                p.values(first,second)
        g[0]["ce"]+=.5
        with self.assertRaisesRegex(ValueError,"prefix"):
            p.values(g,n)
        with self.assertRaisesRegex(ValueError,"missing"):
            p.checks([x for x in c if x["mode"]=="repeat"])

