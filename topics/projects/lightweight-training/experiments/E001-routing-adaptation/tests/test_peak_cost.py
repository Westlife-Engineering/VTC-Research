"""Synthetic guards on A12d. No panel access."""
import unittest
from lt.peak_cost import ORDER, STEPS, path_for, reached


def grid():
    return {(m,t):x for m,row in zip(ORDER,((1.3,1.2,.9),(1.1,1.,.95),(1.2,.9,.94)))
            for t,x in zip(STEPS,row)}


class PeakCost(unittest.TestCase):
    def test_paths(self):
        expectations={"center":(384,0,"base"),"top1_96":(576,3,"slow"),
                      "top1_192":(768,3,"fast"),"stages":(672,5,"fast"),
                      "top2_96":(864,5,"fast"),"full":(1152,3,"base")}
        for name,want in expectations.items():
            steps,queries,pick=path_for(grid(),name)
            self.assertEqual((sum(steps.values()),len(queries),pick),want)
            self.assertEqual(steps[pick],384)
            self.assertTrue(all(t<=steps[m] for m,t in queries))

    def test_ties_and_incomplete(self):
        g=grid()
        g["slow",384]=g["fast",384]
        self.assertEqual(path_for(g,"top2_96")[-1],"slow")
        g.pop(("base",192))
        with self.assertRaisesRegex(ValueError,"grid"):
            path_for(g,"full")

    def test_targets(self):
        p=dict(ce=.91,visible_singles=78,visible_vis_alarm=204,normal_vis_alarm=42,invisible_vis_alarm=22)
        self.assertTrue(all(reached(p,p).values()))
        for k,d in (("normal_vis_alarm",1),("invisible_vis_alarm",1),("visible_vis_alarm",-1)):
            other={**p,k:p[k]+d}
            self.assertEqual(reached(other,p),dict(ce=True,triples=True,joint=False))
        self.assertEqual(reached(dict(p,ce=.95),p),dict(ce=False,triples=True,joint=True))

