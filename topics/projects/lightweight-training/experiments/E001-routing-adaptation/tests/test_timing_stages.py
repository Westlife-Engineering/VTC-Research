"""T4 uses no live CUDA device in these tests. T1 replay augments real data only in memory."""
from copy import deepcopy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import torch

from lt import timing_stages as t


class Event:
    tick = 0

    def __init__(self, *, enable_timing):
        assert enable_timing

    def record(self, stream):
        assert stream == "mock"
        Event.tick += 1
        self.time = Event.tick

    def elapsed_time(self, other):
        return (other.time-self.time)*1e-3


def fake():
    return patch.multiple(torch.cuda, Event=Event, current_stream=lambda *a: "mock", synchronize=Mock(),
                          reset_peak_memory_stats=Mock(), memory_allocated=lambda: 1,
                          max_memory_allocated=lambda: 2, max_memory_reserved=lambda: 3)


class Host:
    side = 448

    def __init__(self):
        self.vi = torch.nn.Identity()
        self.lm = torch.nn.Identity()
        self.text = SimpleNamespace(encode=Mock(), tok=SimpleNamespace(decode=lambda x: "A"))
        self.feature = torch.arange(256*4.).reshape(256, 4)

    def visual(self, image):
        assert image.size == (448, 448)
        z = self.vi(self.feature)
        return dict(z=z, h16=z.unsqueeze(-1), hw=(16, 16))

    def pack(self, slots, prompt, model):
        return torch.cat([s["z"] for s in slots]), slots[-1]["idx"], [0, 1], []

    def logits(self, batch):
        return self.lm(torch.tensor([[2., 1., 0.]]))


def artificial(end):
    # Fixed synthetic scale proportional to T1's wall span. Never treat as observed stage times.
    h = [i*end//10 for i in range(10)]
    return dict(host_ns=h, record_ns=[1]*10, stream_ms=[end/1e7]*9, span_ms=end*.9e-6)


class ClockTest(unittest.TestCase):
    def test_execution_order_and_equivalence(self):
        host = Host()
        args = host, [Image.new("RGB", (32, 32))]*2, dict(letters=["A", "B"])
        with fake():
            clock = t.Clock("cpu")
            for k in (256, 64, 16):
                cfg = dict(route="wide" if k < 256 else "full", k=k, ref_k=[16])
                base = t.t1.run_one(*args, cfg, None)
                torch.cuda.synchronize.reset_mock()
                with clock.observe(host):
                    trial = t.run_one(*args, cfg, None, clock)
                self.assertEqual(torch.cuda.synchronize.call_count, 2)
                self.assertEqual(len(trial["stages"]["host_ns"]), 10)
                t.components(trial)
                for key in base.keys()-{"elapsed_ns"}:
                    self.assertEqual(base[key], trial[key])
        self.assertEqual(host.text.encode.cache_clear.call_count, 6)

    def test_bad_sequence_and_cleanup(self):
        host = Host()
        with fake():
            clock = t.Clock("cpu")
            with self.assertRaisesRegex(ValueError, "boundary"):
                with clock.observe(host):
                    clock.reset()
                    clock.mark("start")
                    host.lm(torch.ones(1))
            self.assertFalse(host.vi._forward_pre_hooks)
            self.assertFalse(host.lm._forward_hooks)

    def test_span(self):
        x = dict(elapsed_ns=10000000, stages=artificial(10000000))
        v = t.components(x)
        self.assertAlmostEqual(v["host.fence"], 1.)
        self.assertAlmostEqual(v["stream.residual"], 1.)
        for key in ("host", "stream"):
            self.assertAlmostEqual(v[key+".query"]+v[key+".reference"]+v[key+".after_images"], 9.)
        for key in ("host_ns", "record_ns", "stream_ms", "span_ms"):
            bad = deepcopy(x)
            if key == "span_ms":
                bad["stages"][key] += .5
            else:
                bad["stages"][key][1] = -1
            with self.assertRaises(ValueError):
                t.components(bad)

    def test_cancellation(self):
        labels = ["stream.prefill", "stream.head", "elapsed"]
        a = np.zeros((8, 3, 3, len(labels)))
        a[:, :, 1] = [10, 1, 11]
        a[:, :, 2] = [8, 3, 11]
        rows = t.paired(a, ["full", "64", "16"], labels, ["vis"]*8, 32, 5)
        subset = [x for x in rows if x["reference"] == "64" and x["field"] == "all"]
        for row, expected in zip(subset, (-2, 2, 0), strict=True):
            np.testing.assert_allclose([row[k] for k in ("delta_ms", "lo", "hi")], expected)


@unittest.skipUnless(os.environ.get("LT_T4_REPLAY") == "1", "registered T1 only")
class PriorTest(unittest.TestCase):
    def test_prior(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
        config, meta, path = t.prior()
        spec = t.read(Path(os.environ["LT_EXP"])/"configs/t4.json")
        cfg = {**config, **spec["common"], **spec["jobs"][0]}
        names = t.protocol(cfg, config)
        self.assertEqual(meta["arms"], names)
        for override in [dict(timing_stages="other"), dict(precision="float32"), dict(feature="map"),
                         dict(parents=config["parents"]), dict(timing_arms=list(reversed(cfg["timing_arms"])))]:
            with self.assertRaises(ValueError):
                t.protocol(dict(cfg, **override), config)
        _, measured, sha = t.timing_panel()
        self.assertEqual(sha, meta["selection"])
        raw = [json.loads(line) for line in path.read_text().splitlines()]
        for x in raw:
            x["stages"] = artificial(x["elapsed_ns"])
        result = t.summary(measured, names, raw, path, draws=t.DRAWS)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["replay_exact"], 1776)
        observed = result["direct"]["observed"]["rows"][2]
        self.assertAlmostEqual(observed["delta_ms"], 0.066892)
        self.assertAlmostEqual(observed["delta_ms_lo"], -0.68685665)
        self.assertAlmostEqual(observed["delta_ms_hi"], 0.7693720125)
        projected = result["direct"]["ideal_gpu_resident_ref"]["rows"][2]
        self.assertAlmostEqual(projected["ms"], .8*observed["ms"], places=5)
        self.assertEqual(result["lengths"][names[2]]["vis"], [92])
        raw[0]["options"][0] += 1
        with self.assertRaisesRegex(ValueError, "options"):
            t.replay(raw, path)


if __name__ == "__main__":
    unittest.main()
