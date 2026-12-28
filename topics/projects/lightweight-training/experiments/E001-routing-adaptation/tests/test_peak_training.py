import unittest
from copy import deepcopy
from unittest.mock import patch

import torch

from lt import peak_training as pt


class Sweep(unittest.TestCase):
    def test_empty_optimizer(self):
        src = dict(step=0,weights={"p":torch.ones(3)},gpu=torch.ones(3),
                   opt=dict(param_groups=[dict(lr=.0001,initial_lr=.0001,weight_decay=0.)],state={}),
                   scheduler=dict(base_lrs=[.0001],_last_lr=[.0001]))
        for peak in (.0002,.00005):
            dst = deepcopy(src)
            dst["scheduler"].update(base_lrs=[peak],_last_lr=[peak])
            dst["opt"]["param_groups"][0].update(lr=peak, initial_lr=peak)
            pt.peak_initial(src,dst,peak)
            for key in ("gpu","weights","opt","scheduler"):
                altered = deepcopy(dst)
                if key=="gpu":
                    altered[key][0]=0
                elif key=="weights":
                    altered[key]["p"][2]=0
                elif key=="opt":
                    altered[key]["state"][1]={}
                else:
                    altered[key]["base_lrs"][0]=1.e-4
                self.assertRaises(ValueError,pt.peak_initial,src,altered,peak)
        self.assertEqual(src["scheduler"]["base_lrs"],[1.e-4])

    def test_pair_labels(self):
        x = {(a,p+m):{t:1. for t in pt.rm.TIMES} for a in pt.rm.BOTH
             for p in ("","warm_") for m in pt.RATES}
        with patch.object(pt.rm,"tensor",lambda r,t:{"x":torch.tensor([float(t)])}):
            rows = list(pt.motion(x))
        self.assertEqual(len(rows),40)
        matched = [r for r in rows if r["equal_sum"]]
        self.assertEqual(len(matched),4)
        for r in matched:
            self.assertEqual(r["step"],384)
            self.assertEqual(r["constant"]*2,r["cosine_peak"])
