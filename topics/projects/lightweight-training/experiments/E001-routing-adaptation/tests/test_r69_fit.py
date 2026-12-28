"""CPU tests with frozen training IDs, deterministic synthetic tensors and no model load."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
import torch

from lt.data import load_rows
from lt.host import Host, BF
from lt.locks import digest
from lt.r69_fit import TRAIN, TAPS, LAYERS, fit, _normals
from lt.routes_r69 import _verified_cut, gate_score


class SyntheticHost(Host):
    def __init__(self, root, side=112):
        self.device = torch.device("cpu")
        self.side, self.n, self.taps = side, (side//28)**2, TAPS
        self.inverse = torch.arange(self.n).flip(0)
        self.cache_dir = root
        self.calls = []
        self.writes = self.hits = 0

    def rgb(self, uri):
        return uri

    def visual(self, uri):
        seed = int(uri.rsplit("#", 1)[1][:12], 16)
        gen = torch.Generator().manual_seed(seed)
        edge = self.side // 28
        return dict(z=torch.randn(self.n, 3584, generator=gen).to(BF), hw=(edge, edge),
                    **{f"h{t}": torch.randn(self.n, 4, 1280, generator=gen).to(BF) for t in TAPS})

    def images(self, row, slots, **kwargs):
        self.calls.append((row["view_id"], list(slots)))
        # Exercise the real cache write and readback on the first pair only.
        return super().images(row, slots, cache=len(self.calls) == 1, **kwargs)


class TestR69Fit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = load_rows(TRAIN)
        cls.normals = [r for r in cls.rows if r["visibility"] == "normal"]

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.host = SyntheticHost(self.out)
        self.c = dict(side=112, taps=list(TAPS), slots=[0], soft_limit=300, panels=["route"])

    def run_fit(self, rows):
        with contextlib.redirect_stdout(io.StringIO()):
            return fit(self.host, rows, self.c, self.out, time.monotonic())

    def test_one_shot(self):
        self.verify(1, self.rows)

    def test_two_shot_normals_only(self):
        self.verify(2, self.normals)

    def verify(self, shot, rows):
        self.c["slots"] = list(range(shot))
        summary = self.run_fit(rows)
        self.assertEqual(summary, json.loads((self.out / "fit.json").read_bytes()))
        self.assertTrue(summary["complete"] and summary["usable"])
        self.assertEqual((summary["processed"], summary["unique_supports"]), (192, 103*shot))
        gate = json.loads((self.out / "gate.json").read_bytes())
        self.assertEqual(set(gate["counts"].values()), {8})
        self.assertEqual(len(gate["counts"]), 24)
        self.assertEqual(summary["gate_sha256"], digest(self.out / "gate.json"))
        self.assertEqual(summary["gate_content_sha256"], gate["sha256"])
        logs = [json.loads(s) for s in (self.out / "scores.jsonl").read_text().splitlines()]
        self.assertEqual(len(logs), 192)
        self.assertEqual(self.host.calls, [(r["view_id"], self.c["slots"]) for r in self.normals])
        for i, (log, row) in enumerate(zip(logs, self.normals, strict=True)):
            self.assertEqual(log["ordinal"], i)
            self.assertEqual(self.rows[log["route_index"]], row)
            self.assertEqual(log["query"]["view_id"], row["view_id"])
            self.assertEqual([r["view_id"] for r in log["supports"]], row["support_view_ids"][:shot])
            self.assertEqual(log["F"], sum(log["values"]))
        scores = np.array([r["F"] for r in logs])
        median = np.median(scores)
        mad = np.median(abs(scores - median))
        self.assertEqual(_verified_cut(gate, shot, (4, 4)), median + 1.255*1.4826*mad)
        example = json.loads((self.out / "example.json").read_bytes())
        self.assertEqual(example["record"], logs[0])
        self.assertEqual(len(example["inputs"]), 1+shot)
        self.assertEqual(example["inverse"], self.host.inverse.tolist())
        self.assertEqual(list(example["maps"]), list(LAYERS))
        top = np.sort(np.array(list(example["maps"].values())).sum(0))[-2:]
        self.assertEqual(top.sum(), logs[0]["F"])
        replay = Host.images(self.host, self.normals[0], self.c["slots"], must_hit=True)
        self.assertEqual(self.host.hits, 1+shot)
        self.assertEqual(gate_score(replay), logs[0]["F"])

    def test_population_and_identity(self):
        first, *rest = self.normals
        swapped = dict(first, support_view_ids=first["support_view_ids"][::-1])
        for rows in (rest, rest+[first], [swapped, *rest], [dict(first, camera="C8"), *rest],
                     [dict(first, role="design"), *rest], [first, first, *rest[1:]]):
            with self.assertRaisesRegex(ValueError, "complete route"):
                _normals(rows, self.c)
        with self.assertRaisesRegex(ValueError, "training manifest"):
            _normals(self.rows, dict(self.c, panels=["other"]))
        self.assertFalse(self.host.calls)

    def test_guardrails(self):
        for slots in ([1], [1, 0], [0, 0]):
            self.c["slots"] = slots
            with self.assertRaisesRegex(ValueError, "ordered training"):
                self.run_fit(self.rows)
        self.c.update(slots=[0], taps=[16])
        with self.assertRaisesRegex(ValueError, "matching side"):
            self.run_fit(self.rows)
        self.c.update(taps=list(TAPS))
        self.host.inverse.zero_()
        with self.assertRaisesRegex(ValueError, "permutation"):
            self.run_fit(self.rows)
        self.assertFalse(self.host.calls)

    def test_timeout(self):
        self.c["soft_limit"] = 0
        result = self.run_fit(self.rows)
        self.assertEqual(result, dict(complete=False, processed=0, normals=192))
        self.assertFalse((self.out / "gate.json").exists())

    def test_partial_448_two_shot(self):
        self.host = SyntheticHost(self.out, side=448)
        self.c.update(side=448, slots=[0, 1])
        original = self.host.images

        def stop_after_first(*args, **kwargs):
            self.c["soft_limit"] = 0
            return original(*args, **kwargs)

        self.host.images = stop_after_first
        result = self.run_fit(self.rows)
        self.assertEqual(result, dict(complete=False, processed=1, normals=192))
        self.assertFalse((self.out / "gate.json").exists())
        replay = Host.images(self.host, self.normals[0], [0, 1], must_hit=True)
        example = json.loads((self.out / "example.json").read_bytes())
        self.assertEqual(gate_score(replay), example["record"]["F"])
        self.assertEqual(np.array(list(example["maps"].values())).shape, (4, 256))

    def test_cache_corruption(self):
        original = self.host.images

        def corrupt(*args, **kwargs):
            routes = original(*args, **kwargs)
            routes.q["h24"] = routes.q["h24"].flip(0)
            return routes

        self.host.images = corrupt
        with self.assertRaisesRegex(ValueError, "cache order/value mismatch: h24"):
            self.run_fit(self.rows)
        self.assertFalse((self.out / "gate.json").exists())

    def test_missing_layer_at_448(self):
        self.host = SyntheticHost(self.out, side=448)
        self.c["side"] = 448
        original = self.host.images

        def remove(*args, **kwargs):
            routes = original(*args, **kwargs)
            del routes.refs[0]["h8"]
            return routes

        self.host.images = remove
        with self.assertRaisesRegex(ValueError, "missing or misaligned h8"):
            self.run_fit(self.rows)
        self.assertFalse((self.out / "gate.json").exists())
