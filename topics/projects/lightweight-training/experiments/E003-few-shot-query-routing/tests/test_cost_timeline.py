from contextlib import redirect_stderr, redirect_stdout
import csv
from datetime import datetime
from hashlib import sha256
from html.parser import HTMLParser
import io
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from urllib.parse import unquote
from zoneinfo import ZoneInfo

import cost_timeline as timeline


RUN_ROOT = Path.home() / "vtc-runs/lightweight-training/E003-few-shot-query-routing"
SNAPSHOT = Path(os.environ.get(
    "E003_TIMELINE_SNAPSHOT", RUN_ROOT / "scores/cost-preconfirm-snapshot-tables"
))
SCRATCH = Path(os.environ.get("E003_TIMELINE_SCRATCH", RUN_ROOT / "tmp/timeline-test"))


class EmbeddedData(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.inside = False
        self.contents = ""
        self.ids = set()
        self.duplicate_ids = set()
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        name = dict(attrs).get("id")
        if name:
            if name in self.ids:
                self.duplicate_ids.add(name)
            self.ids.add(name)
        self.inside = self.inside or (tag == "script" and name == "source-data")

    def handle_endtag(self, tag):
        if tag == "script":
            self.inside = False

    def handle_data(self, data):
        if self.inside:
            self.contents += data


@unittest.skipUnless((SNAPSHOT / "source.json").is_file(), "requires the E003 cost snapshot")
class HardwareTimelineTest(unittest.TestCase):
    def setUp(self):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        directory = TemporaryDirectory(dir=SCRATCH)
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "timeline.html"

    def mutable_source(self):
        path = self.output.parent / "cost"
        shutil.copytree(SNAPSHOT, path)
        return path

    def rewrite_handoff(self, source, changed, *, reseal):
        handoffs = source / "handoffs.csv"
        with handoffs.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fieldnames = reader.fieldnames
            rows = list(reader)
        rows[0].update(changed)
        with handoffs.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        if reseal:
            manifest = source / "source.json"
            record = json.loads(manifest.read_bytes())
            record["outputs"]["handoffs.csv"] = sha256(handoffs.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(record), encoding="utf-8")

    def test_snapshot_preserves_card_handoff_boundaries_and_failed_attempt(self):
        model = timeline.build(SNAPSHOT, self.output)
        overview, jobs = model["overview"], model["jobs"]
        self.assertEqual({x["gpu"] for x in jobs}, set(range(8)))
        self.assertEqual(len(jobs), overview["leases"])
        self.assertEqual(overview["failed"], 1)
        self.assertGreater(overview["phase"][0], 0)
        self.assertLess(overview["active_wall"], overview["calendar"])
        self.assertGreater(sum(overview["phase"][1:4]), overview["active_wall"])
        self.assertEqual(sum(len(job["fits"]) for job in jobs), 176)
        self.assertEqual(sum(len(job["masks"]) for job in jobs), 5)

        first = datetime.fromtimestamp(overview["first"], ZoneInfo("Asia/Shanghai"))
        self.assertEqual(first.isoformat(), "2027-01-01T04:01:42.473766+08:00")
        failed, = [job for job in jobs if not job["accepted"]]
        self.assertEqual(failed["action"], "p4_check")
        self.assertEqual(failed["error"], "RuntimeError")
        self.assertLess(failed["start"], failed["handoff"])
        self.assertAlmostEqual(failed["verified"] - failed["handoff"], failed["seconds"], places=5)
        self.assertLess(failed["measurements"]["worker_s"], failed["phases"][2])
        self.assertGreater(failed["restored_mib"], 12000)

    def test_snapshot_cli_round_trip_and_read_only_check(self):
        args = ["--cost-dir", str(SNAPSHOT), "--output", str(self.output)]
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(timeline.main(args))
        previous = self.output.read_bytes()
        text = previous.decode("utf-8")
        parsed = EmbeddedData(text)
        self.assertFalse(parsed.duplicate_ids)
        embedded = json.loads(parsed.contents)
        for name, url in embedded["links"].items():
            if name == "experiment":
                continue
            self.assertEqual((self.output.parent / unquote(url)).resolve(), (SNAPSHOT / name).resolve())
        self.assertEqual(previous, timeline.render(SNAPSHOT, self.output))
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(timeline.main(args + ["--check"]))
        self.output.write_bytes(previous + b"\n")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            timeline.main(args + ["--check"])
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(self.output.read_bytes(), previous + b"\n")

    def test_changed_csv_requires_matching_seal_and_lifecycle(self):
        source = self.mutable_source()
        self.rewrite_handoff(source, {"occupied_before_handoff_s": "9000"}, reseal=False)
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            timeline.build(source, self.output)
        self.rewrite_handoff(source, {"occupied_before_handoff_s": "9000"}, reseal=True)
        with self.assertRaisesRegex(ValueError, "full lease"):
            timeline.build(source, self.output)

    def test_task_labels_survive_html_script_boundaries(self):
        source = self.mutable_source()
        label = "自检 </script><script>data</script> &"
        self.rewrite_handoff(source, {"label": label}, reseal=True)
        html = timeline.render(source, self.output).decode("utf-8")
        self.assertNotIn(label, html)
        jobs = json.loads(EmbeddedData(html).contents)["jobs"]
        self.assertIn(label, [job["label"] for job in jobs])
