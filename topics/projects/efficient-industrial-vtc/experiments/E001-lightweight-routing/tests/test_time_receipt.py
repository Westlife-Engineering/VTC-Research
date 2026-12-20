"""Raw pair inputs must remain bound to the exact launcher that produced them."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ivt.spec import put, sha
from real_eval.latency_power import observations
from real_eval.timescore import check_launcher


class TimeReceiptTest(unittest.TestCase):
    def test_health_setup_and_other_files(self):
        with TemporaryDirectory() as tmp:
            job = Path(tmp) / "job"
            output = job / "output"
            output.mkdir(parents=True)
            summary = dict(gpu="UUID", files={"timing.jsonl.gz": "digest", "setup.json": "digest"})
            put(job / "request.json", dict(run_id=job.name, experiment="E001",
                                           module="real_eval.timing", device="UUID"))
            files = [job / "request.json"]
            for name in ("protocol.json", "summary.json", "health-0.json", "health-1.json",
                         "health-8.json", *summary["files"]):
                file = output / name
                file.write_bytes(b"valid")
                files.append(file)
            manifest = {f.relative_to(job).as_posix(): [f.stat().st_size, sha(f)] for f in files}
            put(job / "exit.json", dict(run_id=job.name, rc=0, conflict=False, files=manifest))
            self.assertEqual(check_launcher(output, summary, [1, 8, 0]), sha(job / "exit.json"))
            for path in files[1:]:
                with self.subTest(name=path.name):
                    path.write_bytes(b"false")
                    with self.assertRaisesRegex(ValueError, "receipt"):
                        check_launcher(output, summary, [1, 8, 0])
                    path.write_bytes(b"valid")

    def test_power_requires_frozen_launcher_digest(self):
        pair = dict(full="/test/full", direction="reverse", gpu=["gpu41", "uuid"],
                    shard=0, full_exit_sha256="a" * 64)
        run = SimpleNamespace(key=("main", 672, "norm-8", "last", "wall", 0, 0, "reverse", "full"),
                              fixed=0, gpu=tuple(pair["gpu"]), exit_sha256="b" * 64)
        with patch("real_eval.latency_power.read_run", return_value=[run]):
            with self.assertRaisesRegex(ValueError, "launcher receipt"):
                observations(dict(pairs=[pair], candidate="norm-8"), None)
