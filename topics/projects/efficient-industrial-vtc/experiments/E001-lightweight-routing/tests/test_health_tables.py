from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from health_sensitivity import point_comparison
from ivt.spec import sha
from real_eval.time_export import LENGTHS, SCHEMA as TIMING_SCHEMA
from real_eval.time_inputs import expected
from real_eval.timewave import DIRECTIONS, ROLES
import health_tables as tables

PIN = "a" * 64
LEAF = {"path": "/example/leaf", "sha256": PIN}


def point(ratio, requests, objects, categories, unique):
    result = dict(requests=requests, unique_questions=unique, objects=objects, categories=categories)
    for metric in tables.METRICS:
        result[metric] = dict(full=dict(p50=100, p95=100),
                              candidate=dict(p50=100 * ratio, p95=100 * ratio), p50_ratio=ratio, p95_ratio=ratio)
    result["output_ids"] = {role: dict(p50=1, p95=1) for role in ("full", "candidate")}
    return result


def attempt(unit, direction, number, rejected):
    arm_rows = []
    for role in ROLES[direction]:
        arm_health = {str(n): dict(clean=not (rejected and n == 1 and role == "full"),
                                    warning_rows={"timed": 0, "warm": int(rejected and n == 1 and role == "full")})
                      for n in LENGTHS}
        arm_rows.append(dict(role=role, health=arm_health, launcher_status="complete", exit_sha256=PIN,
                             device=f'GPU-{unit["gpu"]}', path=f'/{unit["id"]}/{direction}/{number}/{role}'))
    return dict(arms=arm_rows, direction=direction, number=number, wave=LEAF["path"], unit_state_sha256=PIN,
                classification="health-rejected" if rejected else "accepted",
                status="failed" if rejected else "accepted",
                observed_unhealthy_lengths=[1] if rejected else [],
                natural_health="rejected-by-other-length" if rejected else "clean")


def fixture():
    report = dict(units=[], aggregates=[], schema=tables.SCHEMA, diagnostic_only=True,
                  design_sha256=tables.DESIGN_SHA, analyzer_sha256=PIN,
                  leaf=LEAF["path"], leaf_sha256=PIN, waves=[LEAF])
    official = {}
    by_group = {}
    for i, (scope, edge, shard, candidate, projection, suite) in enumerate(sorted(expected("wall"))):
        unit = dict(scope=scope, edge=edge, shard=shard, candidate=candidate, projection=projection,
                    suite=suite, lengths=list(LENGTHS), id=str(i), gpu=shard)
        entry = dict(unit=unit, state="complete", state_sha256=PIN, directions={}, attempts=[])
        report["units"].append(entry)
        receipts = by_group.setdefault(tables.group(unit), [])
        affected = candidate == "norm-3" and projection == "last"
        a, b = (point(ratio, tables.BATCH_COUNTS["main"][shard], 12, 6, tables.BATCH_COUNTS["main"][shard])
                for ratio in (.91 if affected else .89, .89))
        for direction in DIRECTIONS:
            first_number = len(entry["attempts"]) + 1
            if affected:
                entry["attempts"].append(attempt(unit, direction, first_number, rejected=True))
            selected = attempt(unit, direction, len(entry["attempts"]) + 1, rejected=False)
            entry["attempts"].append(selected)
            full, candidate_arm = tables.arms(selected)
            receipts.append(dict(shard=shard, direction=direction, gpu=["gpu41", full["device"]],
                                 **{role: arm["path"] for role, arm in (("full", full), ("candidate", candidate_arm))},
                                 full_exit_sha256=full["exit_sha256"], candidate_exit_sha256=candidate_arm["exit_sha256"]))
            entry["directions"][direction] = dict(
                accepted_attempt=selected["number"], first_complete_attempt=first_number,
                first_complete_diagnostic_only=True, lengths=[
                    dict(fixed=n, accepted=b, first_complete_diagnostic=a, comparable=True,
                         point_comparison=point_comparison(a, b)) for n in LENGTHS])
    report.update(attempt_counts={"accepted": 368, "health-rejected": 8},
                  natural_health_of_rejected={"rejected-by-other-length": 8}, health_rejected_by_length={"1": 8})
    for group, pairs in by_group.items():
        for n in LENGTHS:
            row = dict(zip(tables.FIELDS, group, strict=True), fixed=n)
            a_data, b_data, subset = {}, {}, {}
            for part in tables.PARTITIONS:
                a, b = (point(ratio, 284 if part == "both" else 142, 48, 24, 142)
                        for ratio in (.91 if group[2:4] == ("norm-3", "last") else .89, .89))
                a_data[part], b_data[part] = a, b
                subset[part] = {"all": deepcopy(b)}
                for role in ("full", "candidate"):
                    subset[part]["all"][role] = {metric: b[metric][role] for metric in tables.METRICS}
                    subset[part]["all"][role]["output_ids"] = b["output_ids"][role]
            report["aggregates"].append(dict(**row, accepted=b_data, first_complete_diagnostic=a_data, defects=[],
                                              point_comparison={k: point_comparison(a_data[k], b_data[k])
                                                                for k in tables.PARTITIONS}))
            official[(*group, n)] = dict(**row, complete=True, missing=[], pairs=pairs, subsets=subset,
                                          provisional_latency_checks={"p50_at_least_10pct": True})
    return report, official


class HealthTablesTest(unittest.TestCase):
    def setUp(self):
        self.report, self.official = fixture()

    def test_complete_main_panel_and_card_denominators(self):
        directed, cards = tables.unit_rows(self.report, False)
        rows = tables.comparison_rows(self.report, self.official, directed)
        natural = tables.coverage_summary(tables.focused(rows))
        self.assertEqual(len(rows), 414)
        self.assertEqual((natural["candidates"], natural["comparable_candidates"], natural["crossed_0_90"]),
                         (23, 23, 1))
        self.assertEqual((natural["expected_directions"], natural["accepted_requests_per_arm"]), (184, 23 * 284))
        last = [r for r in tables.card_rows(cards) if r["projection"] == "last"]
        self.assertEqual(sum(r["unhealthy_1"] for r in last), 8)
        self.assertEqual(sum(r["rejected_by_other_length"] for r in last), 8)
        self.assertEqual(sum(r["accepted"] for r in last), 184)
        self.assertEqual(sum(r["attempts"] for r in last), 192)

    def test_missing_unit_and_cross_card_comparison_are_rejected(self):
        unit = self.report["units"].pop()
        with self.assertRaisesRegex(ValueError, "required wall panel"):
            tables.unit_rows(self.report, False)
        self.report["units"].append(unit)
        affected = next(u for u in self.report["units"] if u["attempts"][0]["classification"] == "health-rejected")
        for arm in affected["attempts"][0]["arms"]:
            arm["device"] = "GPU-7"
        with self.assertRaisesRegex(ValueError, "cross-card"):
            tables.unit_rows(self.report, False)

    def test_accepted_receipts_and_point_values_must_reproduce_source(self):
        directed, _ = tables.unit_rows(self.report, False)
        key = next(iter(self.official))
        self.official[key]["pairs"][0]["candidate_exit_sha256"] = "b" * 64
        with self.assertRaisesRegex(ValueError, "receipts"):
            tables.comparison_rows(self.report, self.official, directed)
        self.official[key]["pairs"][0]["candidate_exit_sha256"] = PIN
        self.official[key]["subsets"]["both"]["all"]["e2e"]["p95_ratio"] = .91
        with self.assertRaisesRegex(ValueError, "points"):
            tables.comparison_rows(self.report, self.official, directed)

    def test_export_rejects_pins_and_manifests_output_hashes(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            evidence, timescore, output = (root / name for name in ("health.json", "source.json", "out"))
            source = dict(schema=TIMING_SCHEMA, design_sha256=tables.DESIGN_SHA,
                          provenance="local-measurement", issues=[], pair_groups=list(self.official.values()))
            timescore.write_text(json.dumps(source))
            self.report["source"] = dict(path=str(timescore), sha256=sha(timescore), issues=[])
            evidence.write_text(json.dumps(self.report))
            with self.assertRaises(ValueError):
                tables.export(evidence, "b" * 64, timescore, sha(timescore), output, root)
            with self.assertRaisesRegex(ValueError, "mismatched"):
                tables.export(evidence, sha(evidence), timescore, "b" * 64, output, root)
            with patch.object(tables, "draw", side_effect=lambda _, out, *args: (out / "natural-p50.png").write_bytes(b"figure")):
                proof = tables.export(evidence, sha(evidence), timescore, sha(timescore), output, root)
            self.assertEqual(proof["timescore_sha256"], sha(timescore))
            self.assertEqual(proof["health_sha256"], sha(evidence))
            self.assertEqual(proof["rows"], {"comparisons": 414, "card_health": 12})
            self.assertEqual(proof["files"]["comparisons.csv"]["sha256"], sha(output / "comparisons.csv"))


if __name__ == "__main__":
    unittest.main()
