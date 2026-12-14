"""CPU-only guard checks. No model load or GPU calls."""

from __future__ import annotations
import unittest
import numpy as np
from backend_comparison import within_hardware
from backend_stability import drift, ranked
from backend_timing import health, independent_backend, verify_sdpa
from kernel_summary import intervals
from sdpa import variant, T, ENGINE, OLD
from shared.specs import digest


class BackendChecks(unittest.TestCase):
    def test_separation(self):
        original = health.verify_suites
        with self.assertRaises(ValueError):
            with independent_backend():
                self.assertTrue(health.verify_suites is verify_sdpa)
                raise ValueError("test")
        self.assertTrue(health.verify_suites is original)
        engine = T / ENGINE
        text, a = variant(engine)
        self.assertEqual(a["before"], OLD)
        self.assertEqual(digest(engine), OLD)
        self.assertEqual(
            text.split("    def prepare(")[1], engine.read_text().split("    def prepare(")[1]
        )
        self.assertIn('attention_implementation="sdpa"', text)

    def test_launch_preference(self):
        from backend_timing import first_wave, preferred_cards, verify_config, idrun
        from unittest.mock import patch
        import shared.driver as drv

        for name in ("time3", "time7"):
            d = idrun(name)
            info = preferred_cards(d, verify_config(d)["jobs"])
            cards = info["uuids"]
            assert len(set(cards)) == len(cards) == 8
            # Deliberately busy card 1 must not be offered. Original inventory is restored on exit.
            idle = list(reversed([(j, u) for j, u in enumerate(cards) if j != 1]))
            with patch.object(drv, "inventory_gpu", return_value=idle) as old:
                with patch("time.monotonic", side_effect=[0, 0.1, 2.6, 5.1, 19.1]):
                    with first_wave(info):
                        self.assertEqual([j for j, _ in drv.inventory_gpu()], [0])
                        self.assertEqual([j for j, _ in drv.inventory_gpu()], [0])
                        self.assertEqual([j for j, _ in drv.inventory_gpu()], [0, 2])
                        self.assertEqual([j for j, _ in drv.inventory_gpu()], [0, 2, 3, 4, 5, 6, 7])
                self.assertIs(drv.inventory_gpu, old)

    def test_card_intersection(self):
        def block(uuid, step):
            return [
                dict(
                    arm="D",
                    gpu=uuid,
                    id=str(i),
                    phase=ph,
                    iteration=2 * i + ph,
                    nt=16,
                    ttft=step,
                    e2e=step * 16,
                    tpot=step,
                    peak=1,
                    generated_ids=[1] * 16,
                )
                for ph in (0, 1)
                for i in range(100)
            ]

        records = dict(
            eager={
                ("reading", "V", 16): block("u1", 3),
                ("reading", "C", 16): block("u1", 5),
                ("reading", "Q", 16): block("u2", 1),
            },
            sdpa={("reading", "V", 16): block("u1", 2)[::-1], ("reading", "Q", 16): block("u3", 1)},
        )
        (item,) = within_hardware(records, "3B")
        self.assertEqual(item["uuid"], "u1")
        self.assertEqual(item["visits"], 200)
        self.assertEqual(item["same_ids"], 200)
        self.assertEqual(item["eager_blocks"], 2)
        self.assertEqual(item["sdpa_blocks"], 1)
        self.assertEqual(item["tpot_ratio"], 0.5)
        del records["sdpa"]["reading", "V", 16][0]
        with self.assertRaises(AssertionError):
            within_hardware(records, "3B")

    def test_discordant_transfer(self):
        y = np.array([1, 1, 0, 0], bool)
        categories = np.array(["a"] * 4)
        base = np.array([1, 0, 1, 0], bool)
        other = ~base
        p = drift({}, y, categories, base, other, base)
        self.assertEqual(p[0]["positive_on"], 1)
        self.assertEqual(p[0]["normal_off"], 1)
        self.assertEqual(p[0]["reference_tp"], p[0]["tp"])
        self.assertEqual(p[0]["reference_fp"], p[0]["fp"])
        self.assertEqual(p[1]["positive_off"], 0)
        self.assertEqual(p[2]["normal_on"], 1)

    def test_category_macro_and_ties(self):
        y = np.array([1, 0, 1, 1, 1, 0], bool)
        category = np.array(["a"] * 2 + ["b"] * 4)
        p = np.array([1.0, 0.0] + [0.5] * 4)
        w = np.ones((3, 6))
        ans = ranked(y, category, p, p > 0.5, w)
        for k, v in [("auroc", 0.75), ("recall", 0.5), ("fpr", 0)]:
            np.testing.assert_allclose(ans[k], v)

    def test_original_annotations_only(self):
        import tempfile, gzip, json
        from pathlib import Path
        from kernel_summary import PARTS, describe

        events = []
        for j, part in enumerate(PARTS):
            t = 100 * j
            for category, delay in (("user_annotation", 0), ("gpu_user_annotation", 40)):
                events.append(dict(name="ivr." + part, cat=category, ts=t + delay, dur=40, ph="X"))
            for name, category, d in [
                ("aten::linear", "cpu_op", 1),
                ("cudaLaunchKernel", "cuda_runtime", 4),
                ("gemv", "kernel", 10),
            ]:
                events.append(
                    dict(name=name, cat=category, ts=t + d, dur=5, ph="X", args=dict(correlation=j + 1))
                )
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "synthetic.json.gz"

            def parse():
                with gzip.open(path, "wt") as f:
                    json.dump(dict(traceEvents=events), f)
                rec = dict(
                    trace_bytes=path.stat().st_size,
                    trace_sha=digest(path),
                    visible_devices=1,
                    distributed=False,
                    n_visual=32,
                    n_language=36,
                )
                return describe(path, rec, dict(backend="eager"))

            parts, names = parse()
            self.assertFalse(names)
            self.assertEqual([p["stage"] for p in parts], list(PARTS))
            self.assertTrue(
                all(p["gpu_annotations"] == p["linear"] == p["matrix_kernels"] == 1 for p in parts)
            )
            events.append(events[0])
            with self.assertRaises(AssertionError):
                parse()

    def test_overlap_and_launch(self):
        kernels = [
            dict(ts=t, dur=d, args=dict(correlation=i))
            for i, (t, d) in enumerate([(0, 10), (2, 3), (13, 1), (25, 10), (27, 12)])
        ]
        summary = intervals(kernels, {1: 1, 2: 9, 3: 20, 4: 26})
        self.assertEqual(summary["kernel_union_us"], 25)
        self.assertEqual(summary["no_kernel_us"], 14)
        self.assertEqual(summary["before_next_launch_us"], 6)
        self.assertEqual(summary["late_launch_gaps"], 1)


if __name__ == "__main__":
    unittest.main()
