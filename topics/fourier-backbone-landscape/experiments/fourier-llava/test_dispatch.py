"""CPU regressions: do not query a real GPU or load 7B weights."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from threading import Event, Lock
from unittest.mock import patch
import pipeline
from dispatch import dispatch, supervise
from quality import validate, answer


class DispatchTests(unittest.TestCase):
    def test_busy_first_and_late_card(self):
        seen = []
        guard = Lock()
        started = Event()

        def work(i, card):
            with guard:
                seen.append((i, card))
            started.set()
            time.sleep(0.02)

        dispatch(
            range(8),
            ["0", "1", "2"],
            lambda c: c == "1" or (c == "2" and started.is_set()),
            work,
            lambda: None,
            Event(),
            poll=0.003,
        )
        self.assertEqual(sorted(u for u, c in seen), list(range(8)))
        self.assertEqual({c for u, c in seen}, {"1", "2"})
        self.assertEqual(seen[0][1], "1")

    def test_serial_pin(self):
        for pin, expected in [(None, "1"), ("2", "2")]:
            cards = []
            dispatch(
                range(5),
                ["0", "1", "2"],
                lambda c: c != "0",
                lambda _, c: cards.append(c),
                lambda: None,
                Event(),
                serial=True,
                pinned=pin,
                poll=0.001,
            )
            self.assertEqual(cards, [expected] * 5)

    def test_stall_and_stubborn_descendant(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            code = """import os,signal,time
from pathlib import Path
signal.signal(signal.SIGTERM,signal.SIG_IGN)
if os.fork()==0:Path('descendant').write_text(str(os.getpid()))
while True: print('still noisy',flush=True); time.sleep(.01)"""
            with (path / "run.log").open("w") as log:
                p = subprocess.Popen(
                    [sys.executable, "-c", code],
                    cwd=path,
                    stdout=log,
                    start_new_session=True,
                )
                start = time.monotonic()
                with self.assertRaises(TimeoutError):
                    supervise(
                        p,
                        path,
                        lambda: None,
                        pipeline.atomic,
                        0.4,
                        poll=0.02,
                        grace=0.2,
                    )
            self.assertLess(time.monotonic() - start, 3)
            self.assertEqual(p.returncode, -signal.SIGKILL)
            pid = (path / "descendant").read_text()
            state = Path("/proc") / pid / "stat"
            self.assertTrue(not state.exists() or state.read_text().split()[2] == "Z")
            self.assertIn("No trace", pipeline.read(path / "exit.json")["error"])

    def test_real_child_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            child = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import time; f=open('trace.jsonl','w',1)\nfor i in range(12): print(i,file=f); time.sleep(.05)",
                ],
                cwd=path,
                start_new_session=True,
            )
            supervise(
                child, path, lambda: None, pipeline.atomic, 0.3, poll=0.02, grace=0.1
            )
            self.assertEqual(pipeline.read(path / "exit.json")["code"], 0)

    def test_empty_output_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "native_results.json").write_text(
                json.dumps(
                    {
                        "n-samples": {"gqa": {"effective": 2}},
                        "results": {"gqa": {"exact_match,none": 0.5}},
                    }
                )
            )
            rows = [
                dict(doc_id=0, filtered_resps=[""], exact_match=0),
                dict(doc_id=1, filtered_resps=["dog"], exact_match=1),
            ]
            (p / "native_samples_gqa.jsonl").write_text(
                "\n".join(map(json.dumps, rows))
            )
            (p / "trace.jsonl").write_text(
                "\n".join(json.dumps(dict(doc_id=i, pixels="hash")) for i in range(2))
            )
            info = {}
            self.assertEqual(validate(p, "gqa", 2, info), 0.5)
            self.assertEqual(info["empty_answers"], 1)
            for malformed in [None, [], ["a", "b"]]:
                with self.assertRaises(ValueError):
                    answer(dict(doc_id=0, filtered_resps=malformed))

    def test_change_scope(self):
        import shutil

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for source in pipeline.HERE.glob("*.py"):
                shutil.copyfile(source, root / source.name)
            for name in ("weights.lock.json", "datasets.lock.json"):
                shutil.copyfile(pipeline.HERE / name, root / name)
            with patch.object(pipeline, "HERE", root):
                units = [
                    ("calibrate", "vanilla", "gqa", 12578),
                    ("probe", "f144", "repo", 1),
                    ("measure", "f144", "segments", 16),
                ]
                baseline = [pipeline.signature(u) for u in units]
                with (root / "measure.py").open("a") as f:
                    f.write("\n# changed timing\n")
                after = [pipeline.signature(u) for u in units]
                self.assertEqual(baseline[:2], after[:2])
                self.assertNotEqual(baseline[2], after[2])
                with (root / "llava_entry.py").open("a") as f:
                    f.write("\n# changed adapter\n")
                self.assertNotEqual(baseline[0], pipeline.signature(units[0]))


if __name__ == "__main__":
    unittest.main()
