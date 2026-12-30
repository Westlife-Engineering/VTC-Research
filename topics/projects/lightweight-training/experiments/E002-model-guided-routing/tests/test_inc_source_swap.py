"""Synthetic J5 counterexamples. No accelerator, checkpoints or run data."""
from types import SimpleNamespace
import unittest

import torch

from e002 import inc_source_swap as swap, inc_source_swap_check as check
from e002.inc_ablate_check import positions
from e002.runlog import tensor_digest


def fixture():
    pairs, supports = [], {}
    for i in range(18):
        g = "part"+str(i)
        for j in range(1,6):
            cam = "C"+str(j)
            choices = {r:g+"-"+r+"-"+cam for r in ("R1","R2")}
            for r,k in choices.items():
                supports[k] = dict(view_id=k,product=g,camera=cam,object_id=g+"-"+r,label=r,visibility="normal")
            for b in ("expand_1","expand_2"):
                for _ in range(2):
                    pairs.append(dict(pair_id=str(len(pairs)),batch=b,product=g,camera=cam,support=choices))
    return SimpleNamespace(pairs=pairs,support_rows=supports)


class SourceSwapTests(unittest.TestCase):
    def test_orthogonal_and_reversed(self):
        sample = fixture()
        choices = swap.allocation(sample.pairs)
        check.verify_map(sample,choices)
        self.assertEqual(choices,swap.allocation(sample.pairs[::-1]))
        self.assertEqual(choices["0"],choices["1"])
        self.assertTrue(choices["0"]["01"].endswith("-C2"))
        self.assertTrue(choices["2"]["01"].endswith("-C5"))
        self.assertEqual(set(choices["0"].values()) & set(choices["2"].values()),
                         {choices["0"]["r1"],choices["0"]["00"]})

    def test_unbalanced_or_duplicate(self):
        sample = fixture()
        for altered in (sample.pairs[:-1],sample.pairs[:-1]+[sample.pairs[-2]]):
            with self.assertRaises(ValueError):
                swap.allocation(altered)

    def test_checks_factor_labels_even_when_balanced(self):
        sample = fixture()
        choices = swap.allocation(sample.pairs)
        for d in choices.values():
            d["01"],d["10"] = d["10"],d["01"]
        with self.assertRaises(ValueError):
            check.verify_map(sample,choices)

    def test_distinct_position_origins(self):
        class Fake:
            def template(self,body):
                return body
            def ids_for(self,_,counts):
                return torch.zeros((1,sum(counts)+56),dtype=torch.long)
            def layout(self,ids):
                width = (ids.numel()-56)//2
                return [(15,15+width),(17+width,17+2*width)]
            def text_spans(self,*args):
                return SimpleNamespace(stem=torch.arange(16),options=torch.arange(0))
        lm = Fake()
        a = check.layout(lm,"ad","body")
        b = check.layout(lm,"qwen","body")
        self.assertEqual(a[0],b[0])
        self.assertEqual((a[3],b[3]),(255,103))
        self.assertEqual(a[2],tensor_digest(positions(list(range(576)),list(range(576)),56)))
        self.assertNotEqual(a[2],b[2])
