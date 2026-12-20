from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from diagnostics import accelerated as a


class VerifiedReplay(unittest.TestCase):
    def test_gate_checks_counts_and_peak(self):
        images = [dict(initial=30, repeats=15, uncached=4)]
        stats = dict(routes={"graph": 40, "priming": 5}, eager_layouts=[("type", 72, 30)],
                     peak_device_bytes=19000000000)
        a.verify(stats, images, 19000000000)
        for bad, peak in [(stats, a.g.MAX_DEVICE_BYTES), (dict(stats, eager_layouts=[]), 10),
                          (dict(stats, routes={"graph":49}), 10), (dict(stats, routes={"eager":45}), 10)]:
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                a.verify(bad, images, peak)

    def test_cross_check_first_actual_replay_per_layout(self):
        calls = Counter()
        host = SimpleNamespace(result=None, options=None)
        engine = SimpleNamespace(routes=Counter(), answer=None, sample_memory=lambda: None)
        def run(model, prompt, stim, keep, projection):
            graph = model is not host
            if graph:
                engine.routes["graph"] += 1
            calls[graph] += 1
            return {"k":keep, "text_n":10, "first_hash":str(graph and keep==196)}
        with patch.object(a.g, "GraphB1", return_value=engine), patch.object(a, "generate", side_effect=run):
            replay = a.CheckedReplay(host)
            question = SimpleNamespace(kind="type")
            for k in [72, 72, 192, 72]:
                replay.generate(None, question, k)
            self.assertEqual(calls, {True:4, False:2})
            with self.assertRaisesRegex(ValueError, "Graph changed"):
                replay.generate(None, question, 196)
            self.assertNotIn(("type", 10, 196), replay.checked)

    def test_changed_engine_or_proof_fails_before_loading(self):
        with patch.object(a, "sha", return_value="0"*64), patch.object(a, "read") as load:
            with self.assertRaisesRegex(ValueError, "receipt changed"):
                a.proof("x", "y")
            load.assert_not_called()
