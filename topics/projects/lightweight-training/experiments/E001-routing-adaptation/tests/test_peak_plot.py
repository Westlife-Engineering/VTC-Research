"""Synthetic A12 selection panel. The training CSV has no learning-rate column."""
import unittest
from xml.etree import ElementTree as ET

from lt import peak_plot as p


def sample():
    train, metrics, grid = [], [], []
    for a,s in p.COLUMNS:
        for i,(m,lr) in enumerate(p.RATES.items()):
            for j,t in enumerate(p.STEPS):
                head=dict(arch=a,schedule=s,mode=m,step=t)
                ce=.96-.01*i-.01*j
                train.append(dict(**head,ce=.93,cohort="fixed192",route="all",n=192,
                                  visible=96,normal=48,invisible=48))
                metrics.append(dict(**head,ce=ce,lr=lr,cohort="a6_select",route="all",n=576,
                                    visible=288,normal=144,invisible=144,visible_singles=55,
                                    visible_vis_alarm=204,normal_vis_alarm=30,invisible_vis_alarm=36))
                grid.append(dict(**head,ce=ce,lr=lr,selected=int(i==j==2)))
    return train,metrics,grid


class PeakPlot(unittest.TestCase):
    def test_all_cells(self):
        cells,selected=p.validate(*sample())
        self.assertEqual((len(cells),len(selected)),(36,4))
        self.assertEqual(sum(n.get("stroke-width")=="3" and n.get("stroke")!="none" for n in
                             ET.fromstring(p.render(cells,selected)).iter()),4)

    def test_identity(self):
        train,metrics,grid=sample()
        for broken in (train[1:], train+train[:1]):
            with self.assertRaisesRegex(ValueError,"key|incomplete"):
                p.validate(broken,metrics,grid)
        metrics[0]["lr"]=p.RATES["fast"]
        with self.assertRaisesRegex(ValueError,"peak"):
            p.validate(train,metrics,grid)

    def test_leakage(self):
        train,metrics,grid=sample()
        metrics[3]["cohort"]="a6_recheck"
        with self.assertRaisesRegex(ValueError,"panel"):
            p.validate(train,metrics,grid)

    def test_wrong_pick_or_count(self):
        train,metrics,grid=sample()
        grid[0]["selected"]=1
        with self.assertRaisesRegex(ValueError,"choice"):
            p.validate(train,metrics,grid)
        grid[0]["selected"]=0
        metrics[0]["normal_vis_alarm"]=145
        with self.assertRaisesRegex(ValueError,"answer counts"):
            p.validate(train,metrics,grid)

