"""Support-only paired tie audit and completely tied donor cases."""
import unittest

import numpy as np
import torch

from direction_bank import Geometry
from test_direction_bank import synthetic
import tie_bank as tb
import vote_bank as vb


class TestTieBank(unittest.TestCase):
    def test_paired(self):
        g=Geometry(synthetic(6,18,7),18)
        ids=list("abcdef")
        called=[]
        plans,parts,bad=tb.experiment(g,ids,54,lambda:called.append(1))
        self.assertEqual((len(plans),len(parts),bad,len(called)),(4,28,0,4))
        prior=vb.choose(np.bincount(g.lists[:,:10].ravel(),minlength=108),ids,18,54)
        np.testing.assert_array_equal(plans["origin"]["positions"],prior["vote_quota"])
        records={(t["method"],t["subset"]):t for t in parts}
        orig=records["origin","all"]
        self.assertEqual(orig["mean_delta"],0)
        for m in tb.METHODS:
            row=records[m,"all"]
            self.assertEqual(row["retained"],orig["retained"])
            self.assertEqual(row["none_ten"]-orig["none_ten"],row["zero_new"]-row["zero_relief"])
            self.assertEqual(row["zero_new"],records[m,"lost"]["cells"])
            self.assertEqual(row["zero_relief"],records[m,"relieved"]["cells"])
            self.assertAlmostEqual(row["mean_delta"],row["mean_error"]-orig["mean_error"])
            self.assertEqual(row["cells"],sum(records[m,t]["cells"] for t in ("initial_zero","strict_hit")))

    def test_flat(self):
        unit=torch.tensor([[1.,0.]]).repeat(60,1)
        g=Geometry(unit,12)
        plans,parts,bad=tb.experiment(g,list("abcde"),30,lambda:None)
        self.assertEqual(bad,60)
        for m in tb.METHODS:
            row=plans[m]["metrics"]
            self.assertEqual(row["mean_error"],0.)
            self.assertEqual(row["none_ten"],0)
            self.assertEqual(row["retained"],360)

    def test_empty(self):
        d=dict(hits=np.array([1]),err=np.array([0.]),rank=np.array([1]),same_first=np.array([True]))
        self.assertEqual(tb.describe(d,d,np.array([False])),{"cells":0})


if __name__=="__main__":unittest.main()
