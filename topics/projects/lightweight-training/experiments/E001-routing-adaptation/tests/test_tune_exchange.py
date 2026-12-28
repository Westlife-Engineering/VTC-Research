"""V5 CPU-only checks. No host, images, cache, or real prediction replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from lt import tune_exchange as v5


class TestBranches(unittest.TestCase):
    def test_selection_and_base(self):
        states = {k:{name:torch.tensor([1. if name in v5.BASE else float(value)])
                     for name in v5.BASE+v5.MAP+v5.CONTENT}
                  for k,value in (("E",2),("L",3))}
        for cell in v5.CELLS:
            result = v5.compose(states, cell)
            for names,letter in ((v5.MAP,cell[0]),(v5.CONTENT,cell[1])):
                for name in names:
                    self.assertEqual(result[name].item(), states[letter][name].item())
        states["E"]["base.up.bias"].add_(1)
        with self.assertRaisesRegex(ValueError, "base changed"):
            v5.compose(states,"LE")
        states["L"]["unexpected"] = torch.ones(1)
        with self.assertRaisesRegex(ValueError, "parameter set"):
            v5.compose(states,"LL")

    def test_config_rejects_second_training_source(self):
        def endpoint(k):
            return dict(run_id=k,init=f"/runs/demo/step-{v5.STEP[k]:05d}.pt",init_sha256=k*64)
        pair = {k:endpoint(k) for k in v5.STEP}
        job = v5.job("V3-mixed","v_peak","EL",pair)
        cfg = {**v5.COMMON, **v5.DEFAULTS, **job}
        with patch.object(v5,"native",return_value=pair):
            self.assertEqual(v5.validate(cfg), pair)
            for change in [dict(content_init="/runs/other/step-00192.pt"),
                           dict(exchange_cell="LE"), dict(micro_eval=1),
                           dict(content_control="off"), dict(parents=[])]:
                with self.assertRaises(ValueError):
                    v5.validate({**cfg, **change})

    def test_mask_and_projection(self):
        torch.manual_seed(86)
        net = v5.Comparison(v5.Adapter("m512"),"v_delta")
        states = {}
        for k in v5.STEP:
            for p in net.parameters():
                if p.requires_grad:
                    torch.nn.init.normal_(p, std=.01)
            states[k] = {name:p.clone() for name,p in net.state_dict().items()}
        info, err = v5.exercise(states,"v_delta")
        self.assertLess(err, 1e-5)
        self.assertEqual(info["LE"]["map"], info["LL"]["map"])
        self.assertEqual(info["LE"]["content"], info["EE"]["content"])


class TestIsolation(unittest.TestCase):
    def setUp(self):
        self.original = v5.learn.frozen_init
        self.model = torch.nn.Linear(2,2).requires_grad_(False).eval()
        self.hash = v5.learn.model_hash(self.model)
        self.host = object()
        self.cfg = dict(init="synthetic", routes=["quad"], fields=["vis"], adapter="hybrid")

    def tearDown(self):
        self.assertIs(v5.learn.frozen_init, self.original)

    def test_frozen_loader_called_by_actual_loop(self):
        with TemporaryDirectory() as temp:
            result = v5.replay(self.host, [], self.cfg, Path(temp), 0, self.model, self.hash)
            self.assertEqual(result["weights"], self.hash)

    def test_failure_restores_original(self):
        def abort(host,rows,c,out,start):
            self.assertIs(v5.learn.frozen_init(c,host), self.model)
            raise RuntimeError("simulated failure")
        with patch.object(v5.learn, "evaluate", abort):
            with self.assertRaisesRegex(RuntimeError, "simulated failure"):
                v5.replay(self.host, [], self.cfg, None, 0, self.model, self.hash)

    def test_wrong_call_count_context_and_drift(self):
        for mode in ("never", "twice", "wrong_host", "wrong_config", "drift"):
            def run(host,rows,c,out,start):
                if mode != "never":
                    v5.learn.frozen_init(c.copy() if mode=="wrong_config" else c,
                                         object() if mode=="wrong_host" else host)
                if mode == "twice":
                    v5.learn.frozen_init(c,host)
                if mode == "drift":
                    self.model.weight.add_(1.)
                return dict(weights=self.hash)
            with patch.object(v5.learn, "evaluate", run):
                with self.assertRaises(ValueError):
                    v5.replay(self.host, [], self.cfg, None, 0, self.model, self.hash)
            self.assertIs(v5.learn.frozen_init, self.original)


class TestFactorial(unittest.TestCase):
    def test_effect_sign_and_paired_resampling(self):
        rows = [dict(group_id=str(i), category=str(i//4), visibility="visible" if i%4<2 else "normal")
                for i in range(12)]
        matrix = np.tile(np.array([[1.,0.,1.,1.],[0.,0.,1.,0.]]),(6,1))
        with patch.object(v5.tp,"metrics",return_value=[
                ("singles", np.ones(12,bool), matrix),("auc", np.ones(12,bool), matrix)]):
            table = list(v5.scores("dev1",rows,"V3-mixed","v_peak",dict.fromkeys(v5.CELLS),100))
        self.assertEqual(len(table),24)
        result = {r["contrast"]:r for r in table if r["metric"]=="singles" and r["unit"]=="category"}
        self.assertEqual(result["native"]["delta"],0.)
        self.assertEqual(result["map_at_E"]["down"],6)
        self.assertEqual(result["map_at_L"]["delta"],-.5)
        self.assertEqual(result["content_at_E"]["up"],6)
        self.assertEqual(result["interaction"]["delta"],0.)
        self.assertEqual(result["interaction"]["clusters"],3)
        values = np.array([.9,.4,.6,.3])
        self.assertAlmostEqual(v5.tp.difference(values,v5.EFFECTS["interaction"]), .2)
        with self.assertRaisesRegex(ValueError, "incomplete factorial"):
            list(v5.scores("dev1",rows,"V3-mixed","v_peak",{},100))
