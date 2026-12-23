from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ivt import bisection, timing
from ivt.estimates import cluster_counts
from ivt.route import Arm
from ivt.soft_cost import changes, contrasts, repeated_changes
from ivt.spec import read
from ivt.tables import admit, compile_tables


class SoftCost(unittest.TestCase):
    def test_matched_nonfull_order_and_warmups(self):
        self.assertEqual(len(bisection.requests()),16)
        warm = [dict(id=f"w{i}") for i in range(10)]
        data = [dict(id=f"q{i}") for i in range(5)]
        for k in (3,8):
            by_sample = {}
            for phase in (0,1):
                events = list(bisection.controlled_pairs(Arm("vs",k),0,phase,(data,warm)))
                self.assertEqual(len(events),30)
                self.assertEqual(sum(row["warm"] for row,_,_ in events),20)
                arms = [f"vs-{k}",f"vs_fast-{k}"]
                for j in range(0,len(events),2):
                    (a,x,q),(b,y,r) = events[j:j+2]
                    self.assertEqual(q,r)
                    self.assertEqual([a["slot"],b["slot"]],[0,1])
                    self.assertCountEqual([x.name,y.name],arms)
                    if phase:
                        self.assertEqual(by_sample[q[1]],y.name)
                    else:
                        by_sample[q[1]]=x.name

    def test_isolated_procedure_and_error_exit(self):
        original = timing.pairs
        spec = next(iter(bisection.requests().values()))
        def fail(*args):
            self.assertIs(timing.pairs,bisection.controlled_pairs)
            raise RuntimeError("test only")
        with TemporaryDirectory() as tmp, patch.object(timing,"main",fail):
            folder = Path(tmp)
            with self.assertRaisesRegex(RuntimeError,"test only"):
                bisection.run(folder,*spec[1:])
            self.assertIs(timing.pairs,original)
            self.assertFalse(read(folder/"bisection.json")["full_present"])
            with self.assertRaises(ValueError):
                admit(["bisection","primary"])
            with self.assertRaises(ValueError):
                compile_tables(["bisection"], folder)
            with self.assertRaises(AssertionError):
                bisection.protocol([*spec[:-1],"1"])

    def test_latency_sign_and_ids(self):
        x = np.arange(100,124)
        owners = np.repeat(np.arange(6),4)
        weights = cluster_counts(["one"]*6,203)
        result = contrasts(x,x-15,owners,weights)
        for field in ("lo_ms", "hi_ms", "paired_median_ms", "delta_ms"):
            self.assertAlmostEqual(result[field],15)
        self.assertLess(result["ratio"],1)
        self.assertAlmostEqual(contrasts(x-15,x,owners,weights)["delta_ms"],-15)
        row = dict(id="first",phase=0,input_hash="i",visual_hash="v",position_hash="p",
                   selected_sha="sel",first_hash="x",generated_ids=[1,2],option_logits=[1.1,2.2],
                   first_id=1,raw_response="A")
        self.assertEqual(changes([row],[dict(row,generated_ids=[1,3])])["generated_ids"],1)
        for name, prefix in (("vs-3", "original"), ("vs_fast-3", "fast")):
            a = dict(row, arm=name, slot=0)
            b = dict(a, slot=1, phase=1, raw_response="B", first_id=2, generated_ids=[2,3])
            self.assertEqual(changes([a,b],[a,b])["raw_response"], 0)
            counts = repeated_changes([a,b],prefix)
            for key in ("generated_ids","raw_response","first_id"):
                self.assertEqual(counts[prefix+"_reverse_"+key],1)
            with self.assertRaises(AssertionError):
                repeated_changes([b,a],prefix)
        for key in ("visual_hash","position_hash","selected_sha","input_hash","id","phase"):
            with self.assertRaises(AssertionError):
                changes([row],[{**row,key:"changed"}])
