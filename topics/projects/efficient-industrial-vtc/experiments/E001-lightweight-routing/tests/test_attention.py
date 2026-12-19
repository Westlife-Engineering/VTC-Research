"""Isolated factory, paired identity and effect sign. No benchmark outputs."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from ivt import implicit, timing
from ivt.ablate import CausalMask
from ivt.attention import compare_inputs, switches
from ivt.endpoints import question_metadata
from ivt.spec import read
from ivt.tables import admit
from mmad import SOURCES, TASKS

class Attention(unittest.TestCase):
    def test_restore_factory_and_specs(self):
        rows = list(implicit.requests().values())
        self.assertEqual(len(rows),40)
        self.assertEqual({tuple(v) for v in rows},
                         {("implicit",f"public-{b}",a.name,"last","wall","0")
                          for b in range(4) for a in timing.FREE_COMPARE})
        old = timing.Host
        def make_fake():
            obj = SimpleNamespace(q=SimpleNamespace(create_causal_mask=None, __name__="s2prune.qwen"),
                                  lm=SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa")))
            return obj
        def consume(*args):
            self.assertIsInstance(timing.Host().q, CausalMask)
            raise RuntimeError("simulated exit")
        with TemporaryDirectory() as temp, patch.object(implicit,"Host",make_fake), patch.object(
                timing,"Host",make_fake), patch.object(timing,"main",consume):
            self.assertRaises(ValueError,admit,["primary","implicit"])
            with self.assertRaisesRegex(RuntimeError,"simulated"):
                implicit.run(Path(temp),*rows[0][1:])
            self.assertIs(timing.Host,make_fake)
            self.assertEqual(read(Path(temp)/"attention.json")["spec"],rows[0])
        self.assertIs(timing.Host,old)

    def test_pair_signs(self):
        images = [dict(id=str((src,j)),source=src,category="one",
                       status="normal" if j % 2 else "abnormal",
                       questions=[dict(id=str((src,j,task)),task=task,answer="A")
                                  for task in ([TASKS[0],*TASKS[5:]] if j%2 else TASKS[:6])])
                  for src in SOURCES for j in range(12)]
        meta = question_metadata(images)
        correct = np.ones(len(meta["ids"]),dtype=bool)
        partial = correct.copy()
        partial[1] = False
        rows = switches(images,meta,np.column_stack([partial,correct]),
                        [(0,1,"gain"),(1,0,"loss")])
        self.assertEqual(rows[0]["wrong_to_right"],1)
        self.assertEqual(rows[1]["right_to_wrong"],1)
        self.assertAlmostEqual(rows[0]["delta_pp"],-rows[1]["delta_pp"])
        self.assertGreater(rows[0]["joint_delta"],0)
        self.assertGreater(rows[0]["delta_pp"],0)

    def test_refuse_reordered_or_different_images(self):
        outer = dict(projection="last",id="q",arm="full",visual_hash="v",position_hash="p",
                     input_hash="i",selected_sha=None,raw_response="A",generated_ids=[32],
                     first_id=32,option_logits=[1.,-2.])
        self.assertEqual(compare_inputs([outer],[dict(outer,first_id=33)])["first_id"],1)
        for field in ("id","position_hash","visual_hash","arm","projection","selected_sha"):
            with self.assertRaises(AssertionError):
                compare_inputs([outer],[{**outer, field:"different"}])
