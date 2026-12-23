from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

import time_figures as fig
from real_eval import time_export as timing
from real_eval.timescore import check_equal_time, latency_checks
import timed_tables

FIXED = Path(__file__).resolve().parents[1] / "results" / "real-time"
CAL = FIXED / "cal" / "summary.json", "eb660d48aa8cb7a183412a60aad385328565a39b2aba34bd53ac0eda6513bcb9"
QUICK = FIXED / "quick" / "summary.json", "7950e80c2b9e89a4223781518dabae63580b2af4b7812088f0c6c5fc151d1162"
QA_QUICK = FIXED / "qa-quick" / "summary.json", "055ae1fed9f07bdfa687a632795b02bb33227d683ec383dc0e2b34865bba6956"


def save(path, value):
    raw = (json.dumps(value, indent=2) + "\n").encode()
    path.write_bytes(raw)
    return path, fig.sha256(raw).hexdigest()


def paired_latency(arm, target, baseline, *, wide=True):
    def observed(name, p50, p95, tail):
        px = fig.SCALES.get(name, 672)
        n = (px // 28) ** 2
        k = n if name == "full" or name in fig.SCALES else n // int(name[-1])
        return dict(e2e=dict(p50=p50, p95=p95), ttft=dict(p50=p50 - 110, p95=p95 - 100),
                    output_ids=dict(p50=3, p95=6), shapes=[dict(processor_px=[px, px], n=n, k=k)],
                    p95_tail_objects=tail, min_ids=2, max_ids=7,
                    peak_allocated=17000000000, peak_reserved=17500000000,
                    peak_transient=300000000, decode_ids_per_sec=19, decode_ms_per_id=53)

    result = dict(requests=284, unique_questions=142, objects=48, categories=24, repeats=2000,
                  full=observed("full", baseline, baseline + 55, 9), candidate=observed(arm, target, target + 65, 10))
    for metric in ("e2e", "ttft"):
        f, c = (result[role][metric] for role in ("full", "candidate"))
        p50, p95 = (c[q] / f[q] for q in ("p50", "p95"))
        delta = {q: c[q] - f[q] for q in ("p50", "p95")}
        width = .018 if wide else 0
        result[metric] = dict(
            p50_speedup=1 / p50, p50_speedup_ci=[1 / (p50 + width), 1 / (p50 - width)],
            p50_ratio=p50, p50_ratio_ci=[p50 - width, p50 + width],
            p95_ratio=p95, p95_ratio_ci=[p95 - width, p95 + width],
            p50_diff_ms=delta["p50"], p95_diff_ms=delta["p95"],
            p50_diff_ci_ms=[delta["p50"] - 5, delta["p50"] + 4],
            p95_diff_ci_ms=[delta["p95"] - 5, delta["p95"] + 5])
    return result


def strict_quality(correct, original):
    n = 142
    stays = min(original, correct) - 2
    up, down = correct - stays, original - stays
    delta = 100 * (correct - original) / n
    full, candidate = (dict(correct=count, accuracy=count / n, invalid=10) for count in (original, correct))
    paired = dict(n=n, pieces=48, clusters=48, categories=24, before=original, after=correct,
                  both_right=stays, both_wrong=n - original - up, wrong_to_right=up,
                  right_to_wrong=down, net=up - down, delta_pp=delta, retained=stays / original,
                  lo_pp=delta - 3.2, hi_pp=delta + 2.6, bootstrap_draws=2000)
    return {"all": {"generated": dict(full=full, candidate=candidate, paired=paired)}}


def main_fixture(root):
    """Exercise both production CSV exporters using only a synthetic main timescore payload."""
    cal = fig.Timing(fig.read_publication(*CAL, fig.PUBLIC_TIMING_SCHEMA), "cal")
    lock, _, choices = fig.read_calibration(cal)
    matches = [dict(edge=672, candidate=arm, projection=projection, chosen=row["resize"], status="frozen")
               for (arm, projection), row in choices.items()]
    controls = {(r["chosen"], r["projection"]) for r in matches}
    expected_slots = sorted(timing.slots("main"))
    targets = list(timing.TARGETS)
    medians = [400, 355, 415, 395, 399, 410, 545, 365, 380, 395, 419, 371, 448, 400, 410, 374]
    groups, qa_rows = [], []
    for arm, projection in sorted(set(timing.product(targets, timing.PROJECTIONS)) | controls):
        i = targets.index(arm) if arm in targets else len(targets)
        schedule = [[[1, 130., 8], [8, 0., 8], [0, 90., 8]]]
        if i == 3:
            schedule[0][2][1] = 125.
        if i == 15 and projection == "last":
            qa_rows.append(dict(candidate=arm, projection=projection, status="missing-timing",
                                coverage=dict(timing_complete=False, expected_questions=142,
                                              missing_slots=expected_slots)))
            continue
        control_medians = {"resize-1": 420}
        value = medians[i] if arm in targets else control_medians.get(arm, 380)
        latency = paired_latency(arm, value, 477 + (i % 6) * 5, wide=i != 5)
        pairs = [dict(shard=s, direction=d, gpu=[s], gap_seconds=2.2) for s, d in expected_slots]
        if i == 2:
            pairs[0]["gpu"] = pairs[1]["gpu"] = [4]
        by_task = {"both": {"all": latency}}
        group = dict(scope="main", edge=672, candidate=arm, projection=projection, suite="wall", fixed=0,
                     complete=True, pairs=pairs, missing=[], timing_schedules=schedule, subsets=by_task)
        checks = latency_checks(latency["e2e"])
        if projection == "last":
            group["provisional_latency_checks"] = checks
        groups.append(group)
        quality_by_lane = {lane: strict_quality(58 + i % 11 - lane_i * (i % 3), 62 + lane_i)
                           for lane_i, lane in enumerate(fig.DIRECTIONS)}
        row = dict(candidate=arm, projection=projection, status="paired-coverage-complete",
                   coverage=dict(timing_complete=True, expected_questions=142, expected_objects=48, missing_slots=[],
                                 observed_questions={lane: 142 for lane in fig.DIRECTIONS}, timing_schedules=schedule),
                   latency=by_task, timed_quality=quality_by_lane)
        if projection == "last":
            row["provisional_latency_checks"] = checks
        qa_rows.append(row)

    raw = dict(pair_groups=groups, issues=[], resize_calibration=matches,
               equal_time_retest=check_equal_time(groups, matches), prefix_headroom=[],
               projection_consistency=[], projection_audited=False)
    digest = timing.digest(raw)
    source = timing.Source(digest, raw, lock, True)
    dest = root / "time"
    timing.scope_report("main", [source], {timing.key_for(g): (source, g) for g in groups}, dest, cal.design)
    main_path = dest / "summary.json"
    main_receipt = main_path, fig.sha256(main_path.read_bytes()).hexdigest()
    for row in qa_rows:
        if row["status"] != "missing-timing":
            row["timescore_sha256"] = digest
    placeholder = "c" * 64
    timed_path = save(root / "synthetic-timed-quality.json",
                      dict(schema=timed_tables.TIMED_SCHEMA, source_type="local-measurement", scope="main", edge=672,
                           cohort_sha256=cal.design, analysis_sha256=placeholder, formal_efficiency="undetermined",
                           timing_sources=[dict(summary_sha256=digest, resize_calibration_sha256=lock)],
                           timing_run_receipts=[], rows=qa_rows,
                           quality_source=dict(provenance_sha256=placeholder, calibration_sha256=placeholder,
                                               run_lists_sha256=[placeholder], source_runs=[], threshold=-.75,
                                               noise_band=0)))
    quality = root / "qa"
    timed_tables.export([timed_path], CAL, quality, main_receipt)
    qa_path = quality / "summary.json"
    return main_receipt, (qa_path, fig.sha256(qa_path.read_bytes()).hexdigest())


class TimingFigureInputs(unittest.TestCase):
    def setUp(self):
        self.cal = fig.Timing(fig.read_publication(*CAL, fig.PUBLIC_TIMING_SCHEMA), "cal")
        self.lock, self.curves, self.choices = fig.read_calibration(self.cal)

    def test_committed_calibration_and_quick(self):
        self.assertEqual(len(self.choices), 32)
        self.assertEqual(self.choices["vs-8", "last"]["resize"], "resize-0.8")
        self.assertEqual(self.choices["vs-8", "all"]["resize"], "resize-0.9")
        self.assertEqual(len(self.curves["last"]), 5)
        quick = fig.Timing(fig.read_publication(*QUICK, fig.PUBLIC_TIMING_SCHEMA), "quick")
        qa = fig.Quality(fig.read_publication(*QA_QUICK, fig.SCHEMA), quick, self.cal)
        prefix, vision = fig.read_quick(quick, qa)
        self.assertEqual(len(prefix), 8)
        self.assertAlmostEqual(float(prefix[672, "prefix-3", 8]["route_headroom_ms"]), 14.0368, places=4)
        self.assertEqual(vision[1024, "vs-8"][1][0]["candidate_correct"], "10")

    def test_checks_all_partition_digests_and_frozen_choices(self):
        with TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            root = Path(tmp) / "cal"
            shutil.copytree(CAL[0].parent, root)
            source = root / "summary.json", CAL[1]
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                fig.read_publication(source[0], "0" * 64, fig.PUBLIC_TIMING_SCHEMA)
            peripheral = root / "projection-consistency.csv"
            peripheral.write_bytes(peripheral.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                fig.read_publication(*source, fig.PUBLIC_TIMING_SCHEMA)

        self.cal.book.tables["calibration"][0]["resize"] = "resize-0.5"
        with self.assertRaisesRegex(ValueError, "nearest calibration median"):
            fig.read_calibration(self.cal)

    def test_synthetic_main_joins_preserve_cutoffs_and_partial_cells(self):
        with TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            main_receipt, qa_receipt = main_fixture(Path(tmp))
            main = fig.Timing(fig.read_publication(*main_receipt, fig.PUBLIC_TIMING_SCHEMA), "main")
            book = fig.read_publication(*qa_receipt, fig.SCHEMA)
            qa = fig.Quality(book, main, self.cal)
            times, effects, retests = fig.read_main(main, qa, self.lock, self.choices)
            self.assertEqual(len(times), 16)
            self.assertEqual(retests["uniform-3"][1:3], (.95, "equal-time"))
            self.assertEqual(retests["P61-160510-8"][1:3], (1.05, "equal-time"))
            self.assertEqual(retests["uniform-8"][2], "different-time")
            self.assertEqual(retests["norm-3"][2], "cross-card-retest")
            self.assertEqual(retests["norm-8"][2], "different-timing-schedule")
            self.assertIsNone(times["merger-only-8"])
            self.assertIsNone(effects["merger-only-8"]["forward"])
            self.assertLess(retests["uniform-3"][3]["forward"], 0)
            row = qa.latency["672", "uniform-3", "last", "both", "all", "e2e"]
            row["p50_ratio"] = ".98"
            with self.assertRaisesRegex(ValueError, "p50 ratio"):
                fig.read_main(main, qa, self.lock, self.choices)

    def test_reject_main_receipt_mismatch(self):
        with TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
            main_receipt, qa_receipt = main_fixture(Path(tmp))
            main = fig.Timing(fig.read_publication(*main_receipt, fig.PUBLIC_TIMING_SCHEMA), "main")
            summary = json.loads(qa_receipt[0].read_bytes())
            summary["main_publication"]["summary_sha256"] = "0" * 64
            forged = save(qa_receipt[0], summary)
            with self.assertRaisesRegex(ValueError, "different main-publication receipt"):
                fig.Quality(fig.read_publication(*forged, fig.SCHEMA), main, self.cal)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--render-synthetic":
        parent = Path(sys.argv[2])
        main_receipt, qa_receipt = main_fixture(parent)
        fig.draw(CAL, parent / "synthetic-figures", Path(os.environ["IVT_FONTS"]),
                 main_publication=main_receipt, timed_tables=qa_receipt, synthetic=True)
    else:
        unittest.main()
