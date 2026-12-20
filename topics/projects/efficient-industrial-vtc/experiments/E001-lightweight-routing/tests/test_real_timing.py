from contextlib import redirect_stderr
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
import unittest

import numpy as np

from real_eval.stimuli import Cohort
from real_eval.timing import ARMS, SHARDS, main_pairs, parse_args, requests
from real_eval.timescore import (Run, calibration, check_equal_time, cluster_draws, first_logits,
                                 paired_runs, paired_stats, sample_quantiles)


class TimingInputTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort = Cohort()

    def test_frozen_main_pairs_and_independent_warmups(self):
        cohort = self.cohort
        pairs = main_pairs(cohort)
        self.assertEqual(set(sum(pairs[:4], ())), set(cohort.keys["quick"]))
        names = set()
        for shard in range(SHARDS):
            timed, warm = requests(cohort, "main", shard, "forward")
            rev, rev_warm = requests(cohort, "main", shard, "reverse")
            self.assertEqual(rev, timed[::-1])
            self.assertEqual(rev_warm, warm[::-1])
            images = {q.native_image for q in timed}
            self.assertEqual(len(images), 12)
            self.assertEqual(len({cohort.images[n].category for n in images}), 6)
            self.assertTrue(names.isdisjoint(images))
            for name in images:
                self.assertEqual([q for q in timed if q.native_image == name], cohort.batches["original"][name])
            names.update(images)
            self.assertEqual(len({q.native_image for q in warm}), 10)
            self.assertTrue(all(q.kind == "binary" and q.repeat == 1 for q in warm))
        self.assertEqual(len(names), 48)

    def test_calibration_uses_eight_distinct_normal_images_and_requests(self):
        timed, warm = requests(self.cohort, "cal", 0, "forward")
        self.assertEqual(len(timed), 8)
        self.assertEqual(len({self.cohort.images[q.native_image].category for q in timed}), 8)
        self.assertTrue(all(q.kind == "binary" and q.repeat == 1 for q in timed + warm))
        self.assertTrue({q.native_image for q in timed}.isdisjoint(q.native_image for q in warm))
        self.assertEqual(parse_args(["cal", "resize-1", "last", "forward", "full"]).lengths, [8])
        self.assertEqual(ARMS["prefix-3"].count(576), 192)
        self.assertEqual(ARMS["prefix-8"].count(576), 72)

    def test_high_resolution_excludes_bank_and_main(self):
        for args in (("quick", "AP192-3"), ("main", "prefix-3"), ("quick", "balanced-8")):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args([*args, "last", "forward", "full", "--edge", "1024"])


def request(j, group, category, direction, ms):
    return dict(id=str(j), group=group, category=category, direction=direction, e2e=ms,
                ttft=ms / 2, nt=8, decode_ms=ms / 2, peak=10, reserved=20, transient=3,
                processor_px=[672, 672], n=576, k=192)


def run(direction, role, gpu, start, end, *, clean=True):
    protocol = dict(scope="quick", edge=672, candidate="prefix-3", projection="last", suite="wall",
                    shard=0, direction=direction, role=role, model="locked", dtype="bfloat16",
                    attention="sdpa", tf32=False, batch=1, lengths=[8], timed=[], warm=[])
    info = dict(hostname="gpu41", gpu=gpu, started=start, finished=end, affinity=[0, 1],
                pid=100 + start, driver="3090", torch="2.4.1+cu121")
    return Run(Path(f"{direction}-{role}"), protocol, info, 8, (), clean)


class TimingStatsTest(unittest.TestCase):
    def test_physical_object_resampling_keeps_every_question_and_direction(self):
        groups = [("A", "x", 2), ("A", "y", 1), ("B", "z", 2)]
        full = [request(j, g, cat, direction, 80 + j)
                for cat, g, n in groups for j in range(n) for direction in ("forward", "reverse")]
        cand = [dict(row, e2e=row["e2e"] / 2, ttft=row["ttft"] / 2) for row in full]
        observations = list(zip(full, cand, strict=True))
        draws, objects, categories = cluster_draws(observations, repeats=50)
        self.assertEqual((objects, categories), (3, 2))
        for draw in draws:
            # The four z rows are fixed within B; A always draws two entire objects.
            kept = draw[draw >= 0].tolist()
            counts = [kept.count(j) for j in range(len(full))]
            self.assertEqual(counts[6:], [1, 1, 1, 1])
            self.assertEqual(counts[:4], [counts[0]] * 4)
            self.assertEqual(counts[4:6], [counts[4]] * 2)
            self.assertEqual(counts[0] + counts[4], 2)
        stats = paired_stats(observations)
        self.assertEqual(stats["e2e"]["p50_speedup_ci"], [2.0, 2.0])
        self.assertEqual(stats["e2e"]["p95_ratio_ci"], [.5, .5])

    def test_quantile_ignores_padding(self):
        values = [2, 4, 8]
        draws = np.array([[0, -1, 1, 2], [-1, -1, 2, 1]])
        expected = np.array([np.quantile([2, 4, 8], [.5, .95]), np.quantile([8, 4], [.5, .95])])
        np.testing.assert_allclose(sample_quantiles(values, draws), expected)

    def test_invalid_pair_order_and_cross_direction_card(self):
        ff = run("forward", "full", "GPU-0", 0, 1)
        fc = run("forward", "candidate", "GPU-0", 2, 3)
        rc = run("reverse", "candidate", "GPU-1", 4, 5)
        rf = run("reverse", "full", "GPU-1", 6, 7)
        self.assertEqual(len(paired_runs([ff, fc])[0]), 1)
        pairs, errors = paired_runs([ff, fc, rc, rf])
        self.assertFalse(pairs)
        self.assertIn("different physical GPUs", errors[0]["error"])
        unclean = run("forward", "candidate", "GPU-0", 2, 3, clean=False)
        self.assertIn("unhealthy", paired_runs([ff, unclean])[1][0]["error"])
        late = run("forward", "full", "GPU-0", 4, 5)
        self.assertIn("out of order", paired_runs([late, fc])[1][0]["error"])

    def test_full_logits_exact_bf16_and_digest(self):
        raw = np.array([0x3F80, 0xC000, 0x0000], dtype="<u2").tobytes()
        row = dict(first_offset=0, first_bytes=len(raw), first_hash=hashlib.sha256(raw).hexdigest())
        np.testing.assert_array_equal(first_logits(BytesIO(raw), row), [1.0, -2.0, 0.0])
        with self.assertRaises(ValueError):
            first_logits(BytesIO(raw), dict(row, first_hash="corrupt"))

    def test_calibration_needs_all_scales_on_same_card_and_main_rechecks(self):
        def summary(name, ms, gpu="UUID", scope="cal", fixed=8):
            return dict(scope=scope, edge=672, candidate=name, projection="last", fixed=fixed,
                        suite="wall", complete=True, pairs=[dict(shard=0, gpu=("gpu41", gpu))],
                        subsets={"both": {"all": {"candidate": {"e2e": {"p50": ms}, "shapes": []}}}})

        rows = [summary("uniform-3", 610), *(summary(name, ms) for name, ms in (
            ("resize-0.5", 520), ("resize-0.67", 600), ("resize-0.8", 650),
            ("resize-0.9", 690), ("resize-1", 740),
        ))]
        frozen = calibration(rows)
        self.assertEqual(frozen[0]["chosen"], "resize-0.67")
        incomplete = calibration(rows[:-1] + [summary("resize-1", 740, gpu="other")])
        self.assertEqual(incomplete[0]["status"], "incomplete-calibration")
        main = [summary("uniform-3", 610, scope="main"), summary("resize-0.67", 603, scope="main"),
                summary("uniform-3", 610, scope="main", fixed=0),
                summary("resize-0.67", 650, scope="main", fixed=0)]
        self.assertEqual([x["status"] for x in check_equal_time(main, frozen)], ["equal-time", "different-time"])


if __name__ == "__main__":
    unittest.main()
