from contextlib import redirect_stderr
from dataclasses import replace
import hashlib
from io import BytesIO, StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from real_eval.stimuli import Cohort
from real_eval.timing import ARMS, SHARDS, main_pairs, parse_args, requests
from real_eval.timescore import (FROZEN_PROJECTION_FIELDS, Run, calibration, check_equal_time, latency_checks,
                                 cluster_draws, first_logits, paired_runs, paired_stats, projection_audit,
                                 projection_latency, sample_quantiles, summarize)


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


def observations(direction, role, projection, fixed, *, suite="wall", clean=True):
    order = (("forward", "full"), ("forward", "candidate"),
             ("reverse", "candidate"), ("reverse", "full"))
    start = 100 * fixed + 3 * order.index((direction, role))
    base = run(direction, role, f"GPU-{projection}", start, start + 1, clean=clean)
    protocol = dict(base.protocol, projection=projection, lengths=[fixed], suite=suite)
    inputs = dict.fromkeys(FROZEN_PROJECTION_FIELDS, "frozen")
    inputs.update(prompt_sha256="prompt", rgb_sha256="rgb", kind="binary", route={},
                  processor_px=[672, 672], n=576, k=192)
    rows = []
    for q in (range(2) if direction == "forward" else reversed(range(2))):
        ms = 100 + q if role == "full" else 90 + q
        row = dict(request(q, f"unit-{q}", "category", direction, ms), **inputs)
        row["nt"] = fixed or 3
        if suite == "segments":
            row["parts"] = dict(vision=20, projection=5 if role == "full" else 2)
        rows.append(row)
    return replace(base, protocol=protocol, rows=tuple(rows), fixed=fixed,
                   directory=Path(f"{suite}-{projection}-{fixed}-{direction}-{role}"))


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

    def test_directions_match_selection_and_bank_after_reversing_questions(self):
        runs = [observations(d, r, "last", 8) for d in ("forward", "reverse")
                for r in ("full", "candidate")]
        self.assertEqual(len(paired_runs(runs)[0]), 2)
        reverse = runs.pop()
        row = reverse.rows[0]
        for mismatch in (dict(selected_sha="another-selection"),
                         dict(route={"bank_manifest_sha256": "another-bank"})):
            changed = replace(reverse, rows=(dict(row, **mismatch), reverse.rows[1]))
            pairs, issues = paired_runs([*runs, changed])
            self.assertFalse(pairs)
            self.assertIn("different inputs, selections or banks", issues[0]["error"])

    def test_pacing_is_matched_within_and_across_directions(self):
        runs = [observations(d, r, "last", 8) for d in ("forward", "reverse")
                for r in ("full", "candidate")]
        explicit_zero = replace(runs[0], protocol=dict(runs[0].protocol, rest_ms=[0, 0, 0]))
        self.assertEqual(len(paired_runs([explicit_zero, *runs[1:]])[0]), 2)
        init = replace(runs[0], protocol=dict(runs[0].protocol, setup_full_requests=8))
        self.assertEqual(len(paired_runs([init, *runs[1:]])[0]), 1)
        both = [replace(r, protocol=dict(r.protocol, setup_full_requests=8)) for r in runs]
        self.assertEqual(len(paired_runs(both)[0]), 2)
        changed_schedule = replace(runs[0], protocol=dict(runs[0].protocol, rest_ms=[0, 50, 0]))
        pairs, issues = paired_runs([changed_schedule, *runs[1:]])
        self.assertEqual(len(pairs), 1)
        self.assertIn("different length or inter-request timing schedules", issues[0]["error"])
        reverse = [replace(run, protocol=dict(run.protocol, lengths=[1, 8])) for run in runs[2:]]
        pairs, issues = paired_runs([*runs[:2], *reverse])
        self.assertFalse(pairs)
        self.assertIn("different timing settings", issues[0]["error"])

    def test_fixed_and_natural_projections_use_only_healthy_pairs(self):
        runs = [observations(d, r, p, n, clean=(p, n, d, r) != ("all", 1, "reverse", "candidate"))
                for p in ("last", "all") for n in (1, 8, 0) for d in ("forward", "reverse")
                for r in ("full", "candidate")]
        pairs, issues = paired_runs(runs)
        self.assertEqual(len(pairs), 11)
        self.assertEqual(len(issues), 1)
        rows = summarize(pairs)
        self.assertEqual({(r["projection"], r["fixed"]) for r in rows if not r["complete"]}, {("all", 1)})
        self.assertEqual({r["fixed"] for r in projection_latency(rows)}, {8, 0})
        with patch("real_eval.timescore.projection_rows", return_value={"requests": 2}):
            projections, defects = projection_audit(pairs, None)
        self.assertFalse(defects)
        self.assertEqual(len(projections), 10)
        self.assertEqual({r["key"][5] for r in projections}, {1, 8, 0})
        self.assertFalse(any(r["key"][5:7] == (1, "reverse") for r in projections))

    def test_segment_statistics_stay_with_the_instrumented_suite(self):
        runs = [observations("forward", role, "last", 8, suite=suite)
                for suite in ("wall", "segments") for role in ("full", "candidate")]
        rows = {r["suite"]: r for r in summarize(paired_runs(runs)[0])}
        stats = rows["segments"]["subsets"]["both"]["all"]
        self.assertEqual(stats["full"]["segments"]["projection"], {"p50": 5.0, "p95": 5.0})
        self.assertEqual(stats["candidate"]["segments"]["projection"], {"p50": 2.0, "p95": 2.0})
        self.assertEqual(rows["wall"]["subsets"]["both"]["all"]["candidate"]["segments"], {})

    def test_full_logits_exact_bf16_and_digest(self):
        raw = np.array([0x3F80, 0xC000, 0x0000], dtype="<u2").tobytes()
        row = dict(first_offset=0, first_bytes=len(raw), first_hash=hashlib.sha256(raw).hexdigest())
        np.testing.assert_array_equal(first_logits(BytesIO(raw), row), [1.0, -2.0, 0.0])
        with self.assertRaises(ValueError):
            first_logits(BytesIO(raw), dict(row, first_hash="corrupt"))

    def test_zero_width_interval_does_not_certify_a_latency_gate(self):
        times = dict(p50_ratio=.8, p50_ratio_ci=[.8, .8], p50_speedup_ci=[1.25, 1.25],
                     p95_ratio_ci=[.8, .8])
        self.assertEqual(latency_checks(times), dict(p50_at_least_10pct=True, speedup_ci_above_one=None,
                         p95_ci_within_5pct=None, p95_ci_state="undetermined", p50_ci_at_least_10pct=None))
        times.update(p50_ratio_ci=[.75, .9], p50_speedup_ci=[1.111, 1.333], p95_ratio_ci=[.91, 1.05])
        self.assertEqual(latency_checks(times), dict(p50_at_least_10pct=True, speedup_ci_above_one=True,
                         p95_ci_within_5pct=True, p95_ci_state="within-tolerance", p50_ci_at_least_10pct=True))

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
        main[1]["timing_schedules"] = [((8, 50),)]
        self.assertEqual(check_equal_time(main, frozen)[0]["status"], "different-timing-schedule")
        for ms in (75.99999, 76, 84, 84.00001):
            main = [summary("uniform-3", 80, scope="main"), summary("resize-0.67", ms, scope="main")]
            expected = "equal-time" if ms in (76, 84) else "different-time"
            self.assertEqual(check_equal_time(main, frozen)[0]["status"], expected)


if __name__ == "__main__":
    unittest.main()
