import unittest

import numpy as np

from lt import global_transfer as gt


class GlobalTransfer(unittest.TestCase):
    def test_geometry(self):
        g = [0, 8, 128, 136]
        w = [0, 7, 9, 135]
        x = gt.geometry(dict(visibility="visible", loc="upper-left"), g, w)
        self.assertEqual((x["shared"], x["union"], x["each_only"]), (1,7,3))
        self.assertEqual((x["g_only_true"], x["w_only_true"], x["true_delta"]), (0,1,1))
        self.assertEqual(gt.geometry(dict(visibility="visible",loc="lower-right"),g,w)["true_delta"], -1)
        self.assertTrue(gt.geometry(dict(visibility="normal"),g,g)["same"])
        with self.assertRaises(ValueError):
            gt.geometry(dict(visibility="normal"),g,w[:3])

    def test_contrasts(self):
        plan = gt.contrasts()
        self.assertEqual(len(plan), 14)
        self.assertEqual(plan["single_train_at_w"], (1,3))
        self.assertEqual(plan["rotation_deploy_after_w"], (7,6))
        self.assertEqual(plan["wide_over_mix_at_global"], (2,6))
        for s in ("single", "rotation"):
            pair = plan[s+"_interaction"]
            self.assertEqual(pair, plan[s+"_train_at_w"] + plan[s+"_train_at_g"])
            self.assertEqual((pair[0],pair[2],pair[1],pair[3]),
                             plan[s+"_deploy_after_g"] + plan[s+"_deploy_after_w"])

    def test_strict(self):
        q, p = {}, {}
        for f in gt.FIELDS[:3]:
            ids = ["Yes","No"] if f == "vis" else ["target",gt.NONE,"other"]
            q[f] = dict(option_ids=dict(zip("ABC",ids)),letters=list("ABC"[:len(ids)]),answer="A",target=0)
            p[f] = dict(pred="A",option_order=ids, logits=[3,1] if f=="vis" else [2,1,2])
        r = dict(questions=q,visibility="visible")
        x = gt.observation(r,p)
        self.assertTrue(x["singles"])
        self.assertFalse(x["joint_strict"])
        self.assertTrue(x["tie_pass"])
        for f in ("type","loc"):
            p[f].update(pred="B",logits=[2,4,1])
        x = gt.observation(r,p)
        self.assertFalse(x["singles"])
        self.assertTrue(x["joint_strict"])
        self.assertTrue(x["miss_multiple"])
        p["type"].update(pred="A",logits=[2,1,1])
        self.assertTrue(gt.observation(r,p)["miss_loc"])
        p["type"]["pred"] = "C"
        with self.assertRaises(ValueError):
            gt.observation(r,p)
        p["type"]["pred"] = "A"
        p["loc"]["option_order"] = p["loc"]["option_order"][::-1]
        with self.assertRaises(ValueError):
            gt.observation(r,p)

    def test_transitions(self):
        hits = np.array([[1,0],[1,0],[0,1],[1,1]],bool)
        strict = np.array([[1,1],[0,1],[0,1],[1,1]],bool)
        actual = np.array([[1,1],[1,0],[0,1],[1,1]],bool)
        x = gt.transitions(hits,strict,actual)
        self.assertEqual((x["gain"],x["loss"],x["gain_only_vis"]),(2,1,1))
        self.assertEqual((x["gain_both"],x["gain_loser_only"],x["loss_winner_only"]),(1,1,1))

    def test_median_partition(self):
        values = (2,2,4,1)
        geo = {(i,16):dict(each_only=v,true_delta=i-1) for i,v in enumerate(values)}
        s = dict(gt.strata(range(4),geo,16,"visible"))
        self.assertEqual(s["above_median_swap"], [2])
        self.assertEqual(s["below_or_at_median_swap"], [0,1,3])
        self.assertEqual(s["more_true"], [2,3])
