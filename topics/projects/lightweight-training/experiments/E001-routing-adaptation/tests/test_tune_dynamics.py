"""Synthetic checks only. No model or cached data needed."""
import unittest

import numpy as np
import torch

from lt import tune_dynamics as td


class TestTuneDynamics(unittest.TestCase):
    def test_one_step_and_ties(self):
        labels = np.array(["tiny", "larger"] * 2 + ["normal", "invisible"] * 2)
        ce = np.log(2) * np.ones((8, 3), np.float32)
        u = [dict(ce=ce.mean(), grad=1)]
        result = td.summarize(ce.astype(float), labels, u)
        self.assertAlmostEqual(result["within_batch_auc"], .5)
        self.assertAlmostEqual(result["p_yes_neg"], .5)
        with self.assertRaisesRegex(ValueError, "update mismatch"):
            td.summarize(ce, labels, [dict(ce=2, grad=1)])
        with self.assertRaisesRegex(ValueError, "balance"):
            td.summarize(ce, np.array(["tiny"] * 8), u)

    def test_batch_auc_does_not_mix_model_states(self):
        labels = np.array(["tiny"] * 4 + ["normal"] * 4)  # all positives rank higher locally
        correct = np.repeat([.9, .2, .2, .9], 4)
        ce = -np.log(correct[:, None]) * np.ones((16, 3))
        updates = [dict(ce=block.mean(), grad=1) for block in np.split(ce, 2)]
        out = td.summarize(ce, np.tile(labels, 2), updates)
        self.assertAlmostEqual(out["p_yes_pos"], .55)
        self.assertAlmostEqual(out["p_yes_neg"], .45)
        self.assertEqual(out["within_batch_auc"], 1.)
        ce[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "online CE"):
            td.summarize(ce, np.tile(labels, 2), updates)

    def test_strata(self):
        self.assertEqual(td.stratum(dict(visibility="visible", mask_pixels=2621)), "tiny")
        self.assertEqual(td.stratum(dict(visibility="visible", mask_pixels=2622)), "larger")
        self.assertEqual(td.stratum(dict(visibility="invisible", mask_pixels=0)), "invisible")
        results = list(td.losses(np.ones((2, 3)), np.array(["tiny", "normal"])))
        self.assertEqual([r["stratum"] for r in results], ["all", "tiny", "normal"])
        self.assertEqual(results[0]["n"], 2)

    def test_bias_and_content_disjoint(self):
        start = np.arange(7) / 10.
        squared = np.array([[4., 9., 16., 1., 2., 1., 5.], [1., 1., 36., 4., 8., 1., 6.]])
        state = start.copy()
        updates = []
        for grad in squared:
            state = .999 * state + .001 * grad
            updates.append(dict(grad=np.sqrt(grad.sum()), down=np.sqrt(grad[0]), up=np.sqrt(grad[2])))
        energy = td.discounted_energy(start, state, len(updates))
        self.assertLess(td.verify_energy(energy, updates), 1e-10)
        parts = td.sections(energy)
        self.assertAlmostEqual(parts["content"].sum(), .999 * 8 + 15)
        self.assertAlmostEqual(parts["map"].sum(), .999 * 30 + 42)
        self.assertNotIn("content", td.sections(energy[:4]))
        with self.assertRaisesRegex(ValueError, "Adam/log"):
            td.verify_energy(energy, updates[::-1])

    def test_optimizer_snapshot(self):
        param = torch.ones(2)
        state = dict(step=torch.tensor(1.), exp_avg=param, exp_avg_sq=param.clone())
        opt = dict(state={0:state}, param_groups=[dict(params=[0], lr=.001, weight_decay=0.,
                                                     betas=(.9,.999), amsgrad=False)])
        snap = dict(opt=opt, scheduler=dict(last_epoch=1, _last_lr=[.001]))
        self.assertEqual(td.optimizer_state(snap, [param], 1)[0], 2)
        state["exp_avg_sq"][1] = -.5
        with self.assertRaisesRegex(ValueError, "negative second moment"):
            td.optimizer_state(snap, [param], 1)

    def test_last_step_bias_correction(self):
        # A constant positive gradient drives the same update at every step.
        opt = dict(param_groups=[dict(lr=.001, betas=(.9,.999), weight_decay=0.,
                                      amsgrad=False, maximize=False, eps=1e-8,
                                      params=list(range(7)))], state={})
        for step in (1, 192):
            for i in range(7):
                opt["state"][i] = dict(exp_avg=torch.tensor([1-.9**step]),
                                       exp_avg_sq=torch.tensor([1-.999**step]))
            result = td.last_update(opt, step)
            self.assertAlmostEqual(result["map"], .002)
            self.assertAlmostEqual(result["content"], .001 * np.sqrt(3))

    def test_epoch_pairing_and_direction(self):
        a = {(0, "x"):np.zeros(3), (1, "x"):np.ones(3)}
        b = {(1, "x"):np.zeros(3), (0, "x"):np.full(3, 4.)}
        arms = {"V3-repeat":(a, {48:{"all":np.array([2.,0.])}}),
                "V2-repeat":(b, {48:{"all":np.array([0.,-2.])}})}
        tables = dict(paired=[], geometry=[])
        td.pair(arms, {"x":"normal"}, tables, "map")
        self.assertEqual(tables["paired"][0]["ce"], -1.5)
        self.assertAlmostEqual(tables["geometry"][0]["distance"], np.sqrt(8))
        self.assertEqual(tables["geometry"][0]["cosine"], 0)
        del a[(1, "x")]
        with self.assertRaisesRegex(ValueError, "item pairing"):
            td.pair(arms, {"x":"normal"}, tables, "map")

    def test_cross_window_interaction(self):
        mixed, fresh = td.PAIRS[0]
        def items(order, factor):
            return {i:np.full(3, i * factor) for i in order}
        inputs = {"v_peak":{mixed:items([1, 4, 2, 3], 2), fresh:items(range(1,5), 1)},
                  "v_delta":{mixed:items([1, 4, 2, 3], 4), fresh:items(range(1,5), 6)}}
        cells = list(td.cross_window(inputs, 2))
        self.assertEqual([r["ce"] for r in cells], [3, 12, 6, 9])
        self.assertEqual(sum(r["n"] for r in cells), 4)
        inputs["v_delta"][mixed] = items(range(1,5), 4)
        with self.assertRaisesRegex(ValueError, "feature order"):
            list(td.cross_window(inputs, 2))
