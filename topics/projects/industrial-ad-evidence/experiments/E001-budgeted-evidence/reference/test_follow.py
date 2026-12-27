import unittest
import numpy as np
import torch
from reference.follow import aligned, search
from reference.scores import summarize


class TestFollow(unittest.TestCase):
    def test_neighbor_match(self):
        query = torch.eye(24)
        ref = query.clone()
        ref[[0,1]] = ref[[1,0]]
        exact, local, indices = aligned(query,ref)
        self.assertEqual(exact,1.)
        self.assertEqual(local,0.)
        self.assertEqual(indices[:2].tolist(),[1,0])
        ref[[0,23]] = ref[[23,0]]
        self.assertGreater(aligned(query,ref)[1],0.)

    def test_leave_one_out(self):
        test = []
        for i in range(4):
            test.append(dict(heat={"m":torch.rand(576),"b":torch.rand(576)},record={}))
        fit = np.stack([d["heat"]["b"].numpy() for d in test])
        search(test,fit,True)
        baseline = test[1]["maps"]["z"].copy()
        fit[1] = 0
        search(test,fit,True)
        np.testing.assert_array_equal(test[1]["maps"]["z"],baseline)

    def test_fit_quantile(self):
        data = [dict(id=i,label=i>1,tiny=i>1,scores=dict(a_stop=i)) for i in range(4)]
        fit = [dict(id=i,label=False,scores=dict(a_stop=0)) for i in range(4,20)]
        result = summarize(data,data,fit)
        self.assertEqual(result["arms"]["a_stop"]["alarm"]["normal"],1)
        fit[0]["id"]=0
        with self.assertRaises(ValueError):
            summarize(data,data,fit)
