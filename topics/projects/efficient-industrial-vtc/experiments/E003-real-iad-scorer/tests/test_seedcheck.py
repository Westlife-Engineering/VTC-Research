from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch

import seedcheck as seed
from s0.records import read_json
from test_fit4096 import FIXTURE, _split


class SeedCheckTests(TestCase):
    def test_real_recipe_seed_changes_order_and_produces_exact_cpu_replay(self):
        train, design = _split("train"), _split("design")
        schedules = []
        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            for number in seed.SEEDS:
                directory = seed.arm_directory(Path(temp), number, "pointwise")
                recipe = replace(FIXTURE, epochs=seed.EPOCHS, seed=number)
                kwargs = {"kind": "pointwise", "recipe": recipe, "device": torch.device("cpu"),
                          "gpu_uuid": "cpu-fixture", "invocation": {}}
                result = seed.fit_and_replay(directory, train, design, resume=False, **kwargs)
                run = read_json(directory / "run.json")
                summary = read_json(directory / "summary.json")
                self.assertEqual(run["recipe"], recipe.resolved())
                self.assertEqual(run["train"], train.provenance)
                self.assertEqual(run["design"], design.provenance)
                schedules.append(run["schedule_sha256"])
                self.assertEqual([row["epoch"] for row in summary["epochs"]],
                                 list(range(1, seed.EPOCHS + 1)))
                chosen = min(summary["epochs"], key=lambda row: (row["validation"]["loss"], row["epoch"]))
                self.assertEqual(result["selected"]["epoch"], chosen["epoch"])
                self.assertEqual(result["selected"]["model"], chosen["model"])
                self.assertTrue(result["replay"]["exact_logits"])
                self.assertTrue(result["replay"]["exact_loss"])
                self.assertEqual(result, seed.fit_and_replay(directory, train, design, resume=True, **kwargs))
                logits = directory / chosen["validation"]["logits_file"]
                logits.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "digest-bound artifact"):
                    seed.fit_and_replay(directory, train, design, resume=True, **kwargs)
            self.assertNotEqual(*schedules)

    def test_layout_pins_input_cache_and_independent_launcher(self):
        with TemporaryDirectory() as temp:
            home = Path(temp)
            launcher, cache = home / seed.DIRECTORY / "launcher", home / "cache"
            train, design = (seed.CACHE_DIGESTS[role] for role in ("train", "design"))
            self.assertEqual(seed.check_layout(launcher, cache, train, design), launcher.parent)
            with self.assertRaisesRegex(ValueError, "locked train and design"):
                seed.check_layout(launcher, cache, design, train)
            with self.assertRaisesRegex(ValueError, "absolute original"):
                seed.check_layout(launcher, Path("cache"), train, design)
            with self.assertRaisesRegex(ValueError, "launcher directory"):
                seed.check_layout(home / "launcher", cache, train, design)
