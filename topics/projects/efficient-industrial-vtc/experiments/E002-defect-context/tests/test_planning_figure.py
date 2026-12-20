"""Synthetic regression checks for the prelock-only planning figures."""
import csv
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

import planning_figure as figure


def write_json(path, data):
    payload = json.dumps(data, allow_nan=False).encode()
    path.write_bytes(payload)
    return dict(path=str(path), sha256=sha256(payload).hexdigest())


def chance(count):
    return figure.power_stats.probability(np.arange(256) < count)


class PlanningFigureTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="planning-figure-test-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.prelock = self.root / "prelock.json"
        self.primary_path = self.root / "design-primary-power.json"
        self.summary_path = self.root / "summary.json"
        self.csv_path = self.root / "planning.csv"
        self.refs = {name: dict(path=str(self.root / f"absent-{name}.json"), sha256=char * 64)
                     for name, char in (("design", "b"), ("power", "c"), ("timing_source", "d"))}
        code = {name: "e" * 64 for name in ("power.py", "power_stats.py", "power_primary.py", "receipts.py")}
        self.lock = dict(schema=figure.review.PRELOCK_SCHEMA,
                         protocol=dict(source_role="confirmation", role="sealed-review", category_count=24,
                                       code_sha256={**code, "E001/real_eval/latency_power.py": "f" * 64}),
                         spec=dict(selectors=list(figure.review.SELECTORS), artifacts=self.refs))
        classes = {f"class-{i:02}": 4 for i in range(24)}
        columns = [dict(selector=s, k=k, comparable=96 - i * 24, by_class=dict.fromkeys(classes, 4 - i))
                   for i, (s, k) in enumerate(figure.COLUMNS)]
        rows = []
        for i, n in enumerate(figure.power_stats.PER_CLASS):
            marginal = [min(256, value + i * 35) for value in (215, 106, 170, 38)]
            combined = min(250, 16 + i * 42, *marginal)
            rows.append(dict(allocation="observed-allocation" if i == 0 else f"{n}-per-class", objects=24 * n,
                             primary_5pp_by_column=[chance(k) for k in marginal], primary_5pp_joint=chance(combined),
                             reaches_planning_reference=combined / 256 >= .8,
                             available_intervals=[chance(256) for _ in columns]))
        self.data = dict(schema="e002-primary-planning-v1", provenance="estimate", role="design", scope="all",
                         primary="D-remove-location", metric="location/strict-correct", direction=-1,
                         assumed_true_effect=-.05, outer=256, inner=2000, seed=421024, reference=.8,
                         formal_acceptance_size="insufficient-evidence", cohort="b" * 64, power_sha256="c" * 64,
                         code=code, columns=columns, classes=classes, objects=96, projections=rows)
        self.save_primary()

    def save_primary(self):
        self.refs["joint_planning"] = write_json(self.primary_path, self.data)
        return write_json(self.prelock, self.lock)["sha256"]

    def save_timing(self, *, duplicate=False):
        rows = []
        for i, j, n in product(range(len(figure.TARGETS)), range(len(figure.TIMING_CASES)), figure.latency_power.PER_CLASS):
            arm, case = figure.TARGETS[i], tuple(figure.TIMING_CASES)[j]
            p = chance(min(256, i * 7 + j * 34 + n * 3))
            rows.append(dict(arm=arm, scenario=case, per_class=n, objects=24 * n, rescale=1.,
                             population_p50_ratio=.9, population_p95_ratio=1., p50_coverage=1., p95_coverage=1.,
                             p50_nondegenerate=1., p95_nondegenerate=1., p50_pass=1., p95_pass=1.,
                             timing_pass=p["probability"], timing_mc_lo=p["mc_ci95"][0], timing_mc_hi=p["mc_ci95"][1],
                             timing_ref80=p["probability"] >= .80))
        if duplicate:
            rows[-1] = rows[0]
        with self.csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, rows[0])
            writer.writeheader()
            writer.writerows(rows)
        csv_sha = sha256(self.csv_path.read_bytes()).hexdigest()
        summary = dict(schema="vtc-real-timing-planning-v1", provenance="estimate", formal_size="undetermined",
                       design_sha256="b" * 64, source="d" * 64, algorithm="f" * 64, rows=len(rows),
                       pilot_objects=48, classes=24, outer=256, inner=2000, seed=421025, file_sha256=csv_sha)
        self.refs["timing_power"] = write_json(self.summary_path, summary)
        return write_json(self.prelock, self.lock)["sha256"]

    def test_balanced_observed_allocation_is_reused(self):
        loaded = figure.load_primary(self.lock)
        grid = figure.projections_by_size(loaded)
        self.assertEqual(list(grid), [4, 8, 16, 32, 64, 128])
        self.assertIs(grid[4], loaded["projections"][0])
        self.assertEqual(grid[128]["objects"], 3072)

    def test_unbalanced_allocation_requires_a_separate_four_per_class(self):
        category = next(iter(self.data["classes"]))
        self.data["classes"][category] = 3
        self.data["objects"] = 95
        self.data["columns"][0]["by_class"][category] = 3
        self.data["columns"][0]["comparable"] = 95
        observed = self.data["projections"][0]
        observed["objects"] = 95
        self.save_primary()
        with self.assertRaisesRegex(ValueError, "Allocation grid"):
            figure.load_primary(self.lock)
        self.data["projections"].insert(1, {**observed, "allocation": "4-per-class", "objects": 96})
        self.save_primary()
        loaded = figure.load_primary(self.lock)
        self.assertIs(figure.projections_by_size(loaded)[4], loaded["projections"][1])

    def test_available_zero_distinct_from_no_interval(self):
        row = self.data["projections"][0]
        row.update(primary_5pp_joint=chance(0), primary_5pp_by_column=[chance(0)] * 4,
                   available_intervals=[chance(256)] * 3 + [chance(0)])
        self.save_primary()
        loaded = figure.load_primary(self.lock)
        estimates, usable = figure.planning_series(loaded["projections"][0])
        self.assertEqual([entry["probability"] for entry in estimates], [0] * 5)
        self.assertEqual(usable, [False, True, True, True, False])

    def test_rejects_quick_unbound_and_inconsistent_primary(self):
        self.primary_path.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            figure.load_primary(self.lock)
        self.data["scope"] = "quick"
        self.save_primary()
        with self.assertRaisesRegex(ValueError, "full-design"):
            figure.load_primary(self.lock)
        self.data["scope"] = "all"
        self.data["projections"][0]["primary_5pp_joint"] = chance(65)
        self.save_primary()
        with self.assertRaisesRegex(ValueError, "probabilities disagree"):
            figure.load_primary(self.lock)

    def test_latency_csv_binding_and_full_grid(self):
        self.save_timing()
        summary, values = figure.load_timing(self.lock)
        self.assertEqual(len(values), summary["rows"])
        self.csv_path.write_text("edited", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            figure.load_timing(self.lock)
        self.save_timing(duplicate=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            figure.load_timing(self.lock)

    @unittest.skipUnless(os.environ.get("IVT_FONTS"), "pinned E003 fonts required for PNG rendering")
    def test_render_uses_only_the_bound_aggregates_and_embeds_receipts(self):
        locked_sha = self.save_timing()
        fonts = Path(os.environ["IVT_FONTS"])
        output = self.root / "figures"
        with self.assertRaisesRegex(ValueError, "Frozen file changed"):
            figure.render(self.prelock, "0" * 64, fonts, output)
        self.assertFalse(output.exists())
        primary_only = self.root / "primary-only"
        figure.render(self.prelock, locked_sha, fonts, primary_only)
        self.assertEqual([p.name for p in primary_only.iterdir()], ["e002-primary-planning.png"])
        figure.render(self.prelock, locked_sha, fonts, output, timing=True)
        for name, key in (("e002-primary-planning.png", "Joint planning SHA-256"),
                          ("e001-latency-planning.png", "Timing planning SHA-256")):
            with Image.open(output / name) as image:
                self.assertGreater(image.width, 1000)
                self.assertEqual(image.info["Prelock SHA-256"], locked_sha)
                ref = "joint_planning" if name.startswith("e002") else "timing_power"
                self.assertEqual(image.info[key], self.refs[ref]["sha256"])
        with self.assertRaisesRegex(ValueError, "new output"):
            figure.render(self.prelock, locked_sha, fonts, output)
