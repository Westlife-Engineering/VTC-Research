"""End-to-end synthetic B1 path, selection, duplicate and replay checks."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from diagnostics import runner
from diagnostics.host_records import HostRecord, Request
from ivt.route import Selector
from real_eval.stimuli import Stimulus
from ivt.spec import PROMPT, sha


class MockHost:
    def __init__(self):
        self.calls = self.requests = 0
        self.x = torch.randn((576, 3584), generator=torch.Generator().manual_seed(21))

    def prepare(self, image, text, *, edge, check):
        assert text == PROMPT and edge == 672 and check and image.size == (1024, 1024)
        self.requests += 1
        return SimpleNamespace(shape=(24, 24), grid=[[1, 48, 48]], query=self.x, ref_n=0,
                               qpos=torch.arange(576))

    def options(self, p, labels):
        return [9454, 2753]

    def answer(self, p, keep, projection, *, limit, check):
        assert limit == 32 and check and projection == "last"
        self.calls += 1

    def result(self, p, keep, generated, idx, *, detail):
        assert detail and idx == [9454, 2753]
        return dict(visual_hash="1"*64, input_hash="2"*64, pre_position_hash="3"*64,
                    generated_ids=[9454, 151645], raw_response="Yes", s=.5,
                    selected=keep.tolist() if keep is not None else None, option_logits=[.5, 0.])


class RunnerTests(unittest.TestCase):
    def test_review_consumes_only_the_exact_prelocked_methods_and_checkpoint(self):
        spec = {"selectors": ["uniform", "visionselector"], "artifacts": {}}
        panel = SimpleNamespace(sealed=True)
        args = (Path("review"), "1" * 64)
        locks = ("2" * 64, "3" * 64)
        with patch("diagnostics.controls.review_inputs", return_value=(panel, spec, .2, .01)) as verify:
            methods = tuple(spec["selectors"])
            self.assertEqual(runner.reviewed_panel(*args, methods, None, *locks), (panel, .2, .01))
            verify.assert_called_once_with(*args, locks[1], locks[0])
            with self.assertRaisesRegex(ValueError, "roster"):
                runner.reviewed_panel(*args, ("uniform",), None, *locks)
            with self.assertRaisesRegex(ValueError, "endpoint"):
                runner.reviewed_panel(*args, methods, "4" * 64, *locks)
            spec["selectors"].append("s0")
            spec["artifacts"]["training"] = {"sha256": "5" * 64}
            with self.assertRaisesRegex(ValueError, "endpoint"):
                runner.reviewed_panel(*args, runner.SELECTORS, "4" * 64, *locks)
            self.assertEqual(runner.reviewed_panel(*args, runner.SELECTORS, "5" * 64, *locks),
                             (panel, .2, .01))

    def test_manifest_and_replay_are_bound_to_the_actual_query(self):
        stim = Stimulus("r-test", "binary", PROMPT, "native/sample.png")
        panel = SimpleNamespace(by_view={"A": [stim]}, load=lambda name: Image.new("RGB", (1024, 1024)),
                                images={"A": {}}, mate=lambda name: {}, root=Path("fixture"), sealed=False)
        def fake_build(root, image, mate, rows, selections, **kw):
            self.assertEqual(rows.shape, (576, 3584))
            paths = {"full": None}
            starts = []
            for (method, d), ids in selections.items():
                paths[str(d)] = list(ids)
                starts.append(dict(selector=method, divisor=d, path_id=str(d)))
            return dict(selectors=["uniform"], starts=starts, unique=paths, trace=[])
        with TemporaryDirectory() as td, patch.object(runner, "build", fake_build):
            host = MockHost()
            row = runner.execute_image(host, Selector({"uniform"}, "cpu"), None, panel, "A",
                                       ("uniform",), .5, 0., Path(td))
            self.assertEqual((row["initial"], row["repeats"], row["uncached"]), (3, 9, 3))
            self.assertEqual((host.calls, host.requests), (15, 4))
            self.assertEqual(len(row["artifacts"]), 2)
            f = Path(td) / row["artifacts"][1]["name"]
            self.assertEqual(sha(f), row["artifacts"][1]["sha256"])
            record = json.loads(gzip.decompress(f.read_bytes()))
            self.assertEqual(record["plan_sha256"], row["artifacts"][0]["sha256"])
            self.assertEqual(set(record["replays"]), {"full", "3", "8"})
            req = Request(**(record["request"] | {"source_hw": (1024, 1024)}))
            for key, answer in record["answers"].items():
                self.assertEqual(HostRecord._capture(req, key, answer).sha256, record["hashes"][key])

    def test_tied_pointwise_uses_original_order(self):
        host = MockHost()
        p = host.prepare(Image.new("RGB", (1024, 1024)), PROMPT, edge=672, check=True)
        keep, _ = runner.select(p, None, lambda x, grid: torch.zeros(grid.n), ("s0",))
        self.assertEqual(keep["s0", 8], tuple(range(72)))
        self.assertEqual(keep["s0", 3], tuple(range(192)))
