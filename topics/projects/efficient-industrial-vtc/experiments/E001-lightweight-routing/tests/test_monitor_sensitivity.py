from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import monitor_sensitivity as sensitivity
from real_eval.timescore import paired_stats


HEADER = "unix,temp,sm,bytes,power_mw,reasons,other\n"


def reading(stamp, reasons, other=0):
    return f"{stamp},65,1950,5000,340000,{reasons},{other}\n"


def pair(obj, category, question, direction, kind="binary"):
    full = dict(category=category, group=obj, id=question, direction=direction, kind=kind,
                e2e=100., ttft=90., nt=1, decode_ms=10., peak=1, reserved=1, transient=1,
                n=576, k=576, processor_px=[672, 672])
    candidate = dict(full, e2e=130. if obj == "a1" else 80., ttft=70., k=192)
    return full, candidate


class MonitorSensitivityTest(unittest.TestCase):
    def test_monitor_and_exit_are_both_bound_to_unchanged_bytes(self):
        with TemporaryDirectory() as temp:
            job = Path(temp)
            monitor, exit_file = job / "monitor.csv", job / "exit.json"
            monitor.write_text(HEADER + reading(11, 8))
            raw = monitor.read_bytes()
            digest = sha256(raw).hexdigest()
            exit_file.write_text(json.dumps(dict(run_id=job.name, rc=0, conflict=False, end=20,
                                                 seconds=10, files={monitor.name: [len(raw), digest]})))
            pin = sha256(exit_file.read_bytes()).hexdigest()
            samples, receipt = sensitivity.read_monitor(job, pin)
            self.assertEqual((samples[0]["reasons"], receipt["monitor_sha256"], receipt["exit_sha256"]),
                             (8, digest, pin))
            monitor.write_text(HEADER + reading(11, 4))
            with self.assertRaisesRegex(ValueError, "monitor.csv bytes"):
                sensitivity.read_monitor(job, pin)
            exit_file.write_bytes(exit_file.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "frozen accepted summary"):
                sensitivity.read_monitor(job, pin)

    def test_closed_request_windows_count_readings_and_coverage_separately(self):
        samples = sensitivity.parse_monitor((HEADER + reading(2, 8) + reading(3, 8 | 4) +
                                             reading(5, 32 | 64) + reading(6, 128) + reading(9, 1024)).encode())

        def row(start, finish):
            return dict(id=str(start), kind="binary", category="a", group=f"object-{start}",
                        before={"utc": start}, after={"utc": finish})

        run = SimpleNamespace(summary=dict(started=1, finished=11), directory=Path("/fixture"),
                              rows=[row(3, 5), row(7, 8), row(8.5, 9.5)])
        audit = sensitivity.scan(run, samples)
        self.assertEqual((audit["requests"], audit["covered_requests"], audit["uncovered_requests"],
                          audit["hit_requests"], audit["hit_readings"]), (3, 2, 1, 1, 2))
        self.assertEqual(audit["hit_masks"], dict(exact={8: 1, 96: 1}, by_bit={8: 1, 32: 1, 64: 1, 128: 0}))
        self.assertEqual([r["unix"] for r in audit["events"][0]["readings"]], [3., 5.])
        self.assertEqual(audit["events"][0]["readings"][0]["reasons"], 12)
        run.rows.append(row(9, 10))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            sensitivity.scan(run, samples)

    def test_csv_rejects_conflict_nonmonotonic_timestamps_and_empty_input(self):
        for body, error in ((reading(4, 8, 1), "conflicting"),
                            (reading(4, 8) + reading(3, 8), "nonmonotonic"),
                            (reading("nan", 8), "invalid"), ("", "empty")):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                sensitivity.parse_monitor((HEADER + body).encode())

    def test_one_hit_removes_whole_objects_from_both_arms_tasks_and_directions(self):
        pairs = {d: [pair(obj, cat, q, d, kind) for obj, cat, q, kind in (
            ("a1", "a", "q1", "binary"), ("a1", "a", "q2", "type"), ("a2", "a", "q3", "binary"),
            ("b1", "b", "q4", "binary"))] for d in sensitivity.DIRECTIONS}
        by_direction = {d: SimpleNamespace(full=SimpleNamespace(protocol={"direction": d}), observations=pairs[d])
                        for d in pairs}
        source = {d: {task: paired_stats(rows) for task, rows in sensitivity.by_task(part).items()}
                  for d, part in dict(pairs, both=pairs["forward"] + pairs["reverse"]).items()}
        audit = dict(direction="reverse", role="candidate", hit_requests=2, hit_readings=3, events=[
            {"category": "a", "object": "a1"}, {"category": "b", "object": "b1"}])
        report = sensitivity.compare(dict(candidate="norm-3", subsets=source), list(by_direction.values()), [audit])
        self.assertEqual(report["masked_objects"], [("a", "a1"), ("b", "b1")])
        self.assertEqual(report["retained_objects_by_category"], {"a": 1, "b": 0})
        self.assertEqual(report["hit_counts"]["reverse"]["candidate"], {"requests": 2, "readings": 3})
        for direction, n in (("both", 2), ("forward", 1), ("reverse", 1)):
            groups = report["subsets"][direction]
            result = groups["all"]
            self.assertEqual(result["retained"]["requests"], n)
            self.assertEqual(result["retained"]["unique_questions"], 1)
            self.assertEqual(result["retained"]["full_ms"], {"p50": 100., "p95": 100.})
            self.assertEqual(result["retained"]["candidate_ms"], {"p50": 80., "p95": 80.})
            self.assertEqual(result["lost_categories"], ["b"])
            self.assertEqual(result["status"], "bootstrap-interval-undetermined")
            self.assertIsNone(result["retained"]["all_three"])
            self.assertEqual(groups["type"]["status"], "no-retained-objects")
            self.assertIsNone(groups["type"]["retained"])

    def test_source_pin_and_scope_precede_run_readback(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "summary.json"
            keys = dict(zip(sensitivity.ENDPOINT_FIELDS, sensitivity.ENDPOINT, strict=True))
            group = dict(keys, complete=True, missing=[])
            source = dict(schema=sensitivity.SCHEMA, design_sha256=sensitivity.DESIGN_SHA,
                          provenance="local-measurement", issues=[], pair_groups=[
                              *(dict(group, candidate=arm) for arm in sensitivity.TARGETS),
                              dict(group, candidate="resize-0.8"), dict(group, candidate="prefix-3", fixed=8)])
            raw = json.dumps(source).encode()
            pin = sha256(raw).hexdigest()
            path.write_bytes(raw)
            self.assertEqual(set(sensitivity.selected_groups(path, pin, False)), set(sensitivity.TARGETS))
            self.assertIn("resize-0.8", sensitivity.selected_groups(path, pin, True))
            self.assertNotIn("prefix-3", sensitivity.selected_groups(path, pin, True))
            path.write_bytes(raw + b"\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                sensitivity.selected_groups(path, pin, False)


if __name__ == "__main__":
    unittest.main()
