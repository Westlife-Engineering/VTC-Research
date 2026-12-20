"""CPU-only contract checks. Never load evaluation predictions."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from ivt.ablate import FixedSubset, CausalMask, matrix
from ivt.evidence import coverage, retry_request
from ivt.route import Arm, reshape, uniform


class Identity(unittest.TestCase):
    def test_cutoff_tie_multiplicity_and_order(self):
        from ivt.cutoff_check import verify_boundary
        from ivt.audit import tensor_sha
        scores = np.zeros(576, dtype=float)
        scores[:3] = [3.,2.,2.]
        rec = dict(cut=2., boundary_ties=2, boundary_selected=1, selection_order=[0,2],
                   selected_sha=tensor_sha([0,2]))
        verify_boundary(scores, rec, 2)
        for invalid in (dict(boundary_ties=1), dict(selection_order=[2,0]), dict(boundary_selected=2),
                        dict(selection_order=[0,1]), dict(selection_order=[0,0])):
            self.assertRaises(AssertionError, verify_boundary, scores, {**rec, **invalid},2)

    def test_one_job_multiple_length_parents(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from ivt.queue import latest, lineage
        from ivt.spec import put
        spec = ["timing", "legacy", "vs-3", "last", "wall", "1", "8"]
        with TemporaryDirectory() as tmp, patch("ivt.queue.RUNS",Path(tmp)):
            d = Path(tmp)
            prior = {"1":["a"],"8":["a","b"]}
            put(d/"matrix/test.parents.json", {"job~test": prior})
            for key in ("a","b"):
                put(d/"jobs"/key/"request.json", dict(tag="job", mode="timing", args=spec[1:]))
                put(d/"jobs"/key/"exit.json", dict(rc=0))
                put(d/"jobs"/key/"health-1.json", dict(clean=False))
                put(d/"jobs"/key/"health-8.json", dict(clean=False))
            self.assertEqual(lineage({"job~test":spec}), {"job~test":prior})
            self.assertIsNone(latest(prior))
            self.assertEqual(latest({"1":["a"],"8":["a"]}),"a")
            (d/"jobs"/"b"/"health-8.json").write_text('{"clean": true}')
            self.assertRaises(AssertionError, lineage, {"job~test":spec})

    def test_methods_and_budgets(self):
        for n, short, shorter in [(576, 192, 72), (1369, 456, 171)]:
            for div, target in ((3, short), (8, shorter)):
                arm = Arm("prefix", div)
                prompt = SimpleNamespace(query=range(n))
                route = FixedSubset(arm, n, "cpu")
                k, _ = route.pick(arm, prompt)
                self.assertEqual(k.tolist(), list(range(target)))
                self.assertIs(k, route.pick(arm, prompt)[0])
                self.assertIsNone(route.pick(Arm("full"), prompt)[0])
        for k, h in [(192, 8), (72, 3)]:
            y = np.arange(h) * (24//h) + 12//h
            np.testing.assert_array_equal(uniform(24, 24, k), np.where(np.isin(np.arange(576)//24, y))[0])

    def test_pairing(self):
        tasks = matrix()
        self.assertEqual({k:len(v) for k,v in tasks.items()},
                         {"soft":32, "aspect":40, "parts":152, "preindex":16, "causal":8})
        requests = [tuple(x) for group in tasks.values() for x in group.values()]
        self.assertEqual(len(set(requests)), len(requests))
        for x in requests:
            if x[1].startswith("public"):
                self.assertEqual(x[5:], ("0",))
        for size in [(545, 185), (1741, 1902), (672, 672)]:
            im = Image.new("RGB", size)
            sizes = [reshape(im, Arm("resize", scale=s)).size for s in [.5, .67, .8, .9, 1.]]
            self.assertTrue(all(h % 28 == w % 28 == 0 for w, h in sizes))
            areas = [h*w for w, h in sizes]
            self.assertEqual(areas, sorted(set(areas)))

    def test_no_unmasked_padding(self):
        model = SimpleNamespace(config=SimpleNamespace(use_sliding_window=False, _attn_implementation="sdpa"))
        x = torch.ones(1, 3, 16)
        self.assertIsNone(CausalMask._make_mask(model, x, torch.ones(1, 3))["full_attention"])
        with self.assertRaises(AssertionError):
            CausalMask._make_mask(model, x, torch.tensor([[1, 1, 0]]))
        with self.assertRaises(AssertionError):
            CausalMask._make_mask(model, x, torch.ones(2, 3))

    def test_first_healthy_length(self):
        tasks = {"t": ("legacy", ["timing", "legacy", "vs-3", "last", "wall", "1", "8"])}
        attempts = {("t", "1"): [dict(job="fail", clean=False), dict(job="a", clean=True),
                                 dict(job="b", clean=True)],
                    ("t", "8"): [dict(job="fail", clean=False)]}
        with patch("ivt.evidence.index", return_value=tasks), patch(
                "ivt.evidence.catalogue", return_value=(attempts, [])), patch("ivt.evidence.put") as write:
            kept, ledger, gaps, _ = coverage(["legacy"])
            self.assertEqual(kept, {("t", 1):"a"})
            self.assertEqual([r["accepted"] for r in ledger], [False,True,False,False])
            self.assertEqual(set(gaps), {("t", 8)})
            todo = retry_request(["legacy"], "again")
            self.assertEqual(todo, {"t~again":["timing", "legacy", "vs-3", "last", "wall", "8"]})
            self.assertEqual(write.call_args.args[1], {"t~again":{"8":["fail"]}})

    def test_projection_specific_retry_preserves_other_worker(self):
        tasks = {key:("legacy", ["timing","legacy","norm-3",key,"wall","1","8"])
                 for key in ("last","all")}
        completed = {("last","1"):[dict(job="failed",clean=False)],
                     ("last","8"):[dict(job="passed",clean=True)]}
        running = [dict(tag="all",status="active")]
        with patch("ivt.evidence.index",return_value=tasks), patch(
                "ivt.evidence.catalogue",return_value=(completed,running)), patch("ivt.evidence.put") as write:
            with self.assertRaises(AssertionError):
                retry_request(["legacy"],"both")
            with self.assertRaises(AssertionError):
                retry_request(["legacy"],"too-early",projection="all")
            jobs = retry_request(["legacy"],"one",projection="last")
            self.assertEqual(jobs,{"last~one":["timing","legacy","norm-3","last","wall","1"]})
            self.assertEqual(write.call_args.args[1],{"last~one":{"1":["failed"]}})
            running.clear()
            with self.assertRaises(ValueError):
                retry_request(["legacy"],"never-attempted",projection="all")

    def test_failed_process_is_in_parent_chain(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from ivt.spec import put, read
        tasks = {"t": ("legacy", ["timing", "legacy", "vs-3", "last", "wall", "1", "8"])}
        with TemporaryDirectory() as tmp, patch("ivt.evidence.index", return_value=tasks), patch(
                "ivt.evidence.RUNS", Path(tmp)):
            folder = Path(tmp) / "jobs" / "failed_1"
            put(folder/"request.json", dict(mode="timing",tag="t",args=tasks["t"][1][1:],
                                            run_id=folder.name,index=1,start=300))
            with self.assertRaises(AssertionError):
                retry_request(["legacy"],"retry")
            put(folder/"exit.json", dict(rc=1, run_id=folder.name))
            kept, attempts, missing, exc = coverage(["legacy"])
            self.assertFalse(kept)
            self.assertEqual([r["rc"] for r in attempts], [1,1])
            self.assertTrue(all(not row["accepted"] for row in attempts))
            self.assertEqual(exc[0]["status"], "failed")
            self.assertEqual(retry_request(["legacy"],"retry")["t~retry"], tasks["t"][1])
            self.assertEqual(read(Path(tmp)/"matrix/retry.parents.json"),
                             {"t~retry":{"1":["failed_1"],"8":["failed_1"]}})
