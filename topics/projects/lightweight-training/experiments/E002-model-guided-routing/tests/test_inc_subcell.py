"""CPU checks of the M2 physical block selection and signed contrasts."""
import unittest
import numpy as np

from e002.inc_subcell import project, selection
from e002.inc_subcell_audit import contrasts, summarize


class SubcellTests(unittest.TestCase):
    def test_projection(self):
        data=np.zeros((1024,1024),dtype=bool)
        data[21,21]=True
        data[-1,-1]=True
        area=project(data)
        self.assertEqual(area.sum(),18)
        self.assertEqual(area[0].tolist(),[1,2,2,4])
        self.assertEqual(area[-1].tolist(),[0,0,0,9])

    def test_same_cell(self):
        area=np.zeros((576,4),dtype=int)
        area[:4]=[[1,2,3,0],[2,2,0,0],[1,4,1,1],[5,5,5,5]]
        p=selection(area,[1.]*2304)
        self.assertEqual(p["plans"]["target"],[2,4,5])
        self.assertEqual(p["plans"]["sibling"],[3,6,7])
        self.assertEqual(p["plans"]["whole"],list(range(8)))
        self.assertEqual(p["plans"]["dense_max"],[9])
        self.assertEqual(p["plans"]["dense_min"],[8])
        self.assertEqual(p["uniform"],[3])
        self.assertEqual(p["coverage"]["sibling"],0.)
        self.assertAlmostEqual(p["coverage"]["target"],7/37)

    def test_amplitude(self):
        area=np.zeros((576,4),dtype=int)
        area[0,0]=3
        rms=[1.,.1,.1,1.]+[1.]*2300
        self.assertEqual(selection(area,rms)["plans"]["sibling"],[3])

    def test_unmatched(self):
        area=np.zeros((576,4),dtype=int)
        area[4]=[1,1,1,2]
        p=selection(area,[1.]*2304)
        self.assertEqual(p["plans"],dict(base=[],dense_max=[19],dense_min=[16]))
        self.assertEqual(p["unmatched"],1)
        self.assertNotIn("main",contrasts({"N":{"base":0},"V":{"base":1}}))

    def test_direction(self):
        m=dict(N=dict(base=-1,target=2,sibling=1),V=dict(base=3,target=2,sibling=4))
        self.assertEqual(contrasts(m)["main"],dict(insert=1,remove=2,local=1.5))
        row=dict(eligible=0,dense=0,effects={},coverage={})
        summary=summarize([row])
        self.assertEqual(summary["missing_main"],1)
        self.assertEqual(summary["main"]["local"]["n"],0)
