"""CPU coverage for the blind request and raw replay receipt boundaries."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
import torch

from diagnostics import residual_replay as replay
from diagnostics.host_records import HostRecord
from ivt.model import tensor_hash
from ivt.spec import digest, put, sha


class Panel:
    sealed = False
    sha = replay.runner.DESIGN_SHA
    by_name = {"image": {"view_id": "view"}}
    questions = {
        key: SimpleNamespace(native_image="image", question_id=key, repeat=0, variant="original",
                             kind="binary", prompt=f"Prompt for {key}", labels=("Yes", "No"), limit=32)
        for key in ("q1", "q2")
    }

    def load(self, name):
        assert name == "view"
        return Image.new("RGB", replay.GRID.source_hw[::-1])


class Host:
    def __init__(self):
        self.preparations = []

    def prepare(self, image, text, *, edge, check):
        assert image.mode == "RGB" and edge == 672 and check
        self.preparations.append(text)
        n = replay.GRID.n
        return SimpleNamespace(shape=replay.GRID.shape, grid=[[1, 48, 48]],
                               query=torch.zeros(n, 1), qpos=torch.arange(1, n + 1), ref_n=0)


class Engine:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, stim, keep):
        self.calls.append((stim.question_id, keep.tolist()))
        return result(keep.tolist())


def result(keep):
    n, k, text_n = replay.GRID.n, len(keep), 5
    return dict(n=n, k=k, grid=[[1, 48, 48]], reference_n=0, text_n=text_n, length=k + text_n,
                selected=keep, selected_sha=tensor_hash(torch.tensor(keep)),
                position_hash="1" * 64, pre_position_hash="2" * 64, input_hash="3" * 64,
                visual_hash="4" * 64, first_hash="5" * 64, option_ids=[9454, 2753],
                option_logits=[0.0, 1.0], first_id=2753, generated_ids=[2753, 151645],
                nt=2, stop="eos", raw_response="No", yes=-1.0, no=0.0, s=-1.0, projection="last")


def request(question_id, keep):
    return dict(question_id=question_id, path="r-" + digest(keep), keep=keep, expected_sha256=digest(result(keep)))


def fixture():
    return dict(schema=replay.REQUEST_SCHEMA, design_sha256=replay.runner.DESIGN_SHA, source_sha256="a" * 64,
                rows=[request("q1", list(range(72))), request("q2", list(range(192))),
                      request("q1", list(range(100, 172)))])


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder / "input.json"
        self.panel = Panel()
        self.manifest = fixture()
        put(self.path, self.manifest)
        self.manifest_sha = sha(self.path)
        self.grouped = replay.group_requests(self.panel, self.manifest)

    def test_manifest_digest_exact_fields_and_unique_paths(self):
        manifest, original = replay.load_requests(self.path, self.manifest_sha)
        self.assertEqual(manifest, self.manifest)
        self.assertEqual(original, self.path.read_bytes())
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            replay.load_requests(self.path, "0" * 64)

        mutations = (
            lambda m: m.update(rows=[]),
            lambda m: m["rows"][0].update(answer="No"),
            lambda m: m["rows"][0].update(expected_sha256=False),
            lambda m: m["rows"][0].update(path="full"),
            lambda m: m["rows"][0]["keep"].__setitem__(0, False),
            lambda m: m["rows"][0]["keep"].reverse(),
            lambda m: m["rows"][0]["keep"].__setitem__(-1, 576),
            lambda m: m["rows"].append(m["rows"][0]),
        )
        bad = self.folder / "bad.json"
        for mutation in mutations:
            manifest = deepcopy(self.manifest)
            mutation(manifest)
            bad.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaises(ValueError):
                replay.load_requests(bad, sha(bad))
        bad.write_bytes(self.path.read_bytes().replace(b'"schema":', b'"schema": null, "schema":'))
        with self.assertRaisesRegex(ValueError, "duplicate keys"):
            replay.load_requests(bad, sha(bad))

    def test_sealed_or_unknown_stimulus_is_rejected(self):
        self.panel.sealed = True
        with self.assertRaisesRegex(ValueError, "unsealed"):
            replay.group_requests(self.panel, self.manifest)
        self.panel.sealed = False
        self.manifest["rows"][0]["question_id"] = "review-only"
        with self.assertRaisesRegex(ValueError, "outside the original design roster"):
            replay.group_requests(self.panel, self.manifest)

    def capture(self):
        host, engine = Host(), Engine()
        questions, changed = [], 0
        for qid, rows in self.grouped.items():
            item, count = replay.execute_question(host, engine, self.panel, qid, rows)
            questions.append(item)
            changed += count
        return dict(schema=replay.SCHEMA, questions=questions), changed, host, engine

    def test_fresh_preparation_per_question_and_exactly_three_calls_per_path(self):
        raw, changed, host, engine = self.capture()
        self.assertEqual(host.preparations, ["Prompt for q1", "Prompt for q2"])
        self.assertEqual(engine.calls, [(qid, row["keep"]) for qid, rows in self.grouped.items()
                                       for row in rows for _ in range(3)])
        self.assertEqual(changed, 0)
        normalized = json.loads(json.dumps(raw))
        self.assertEqual(replay.check_results(normalized, self.panel, self.grouped), (9, 0))
        normalized["questions"][0]["paths"][0]["repeats"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete replay"):
            replay.check_results(normalized, self.panel, self.grouped)

    def test_full_receipt_and_counted_difference_in_any_result_field(self):
        raw, _, _, _ = self.capture()
        job = "20261221T010203Z-gpu41-" + "b" * 32
        root = self.folder / "real-jobs"
        directory = root / job
        output = directory / "output"
        output.mkdir(parents=True)
        (output / replay.REQUEST_NAME).write_bytes(self.path.read_bytes())
        proof = {"engine_sha256": "c" * 64}
        protocol_path = output / "protocol.json"
        put(protocol_path, replay.protocol(self.manifest, self.manifest_sha, proof))
        (directory / "output.log").touch()
        (directory / "monitor.csv").touch()
        (directory / "tracked.diff").touch()
        snapshot = {}
        local_core = (Path(replay.__file__).resolve().parents[1] / path for path in replay.residual_summary.CORE)
        for source in (*local_core, *replay.CORE):
            source = source.resolve()
            key = str(source.relative_to(replay.ROOT))
            copy = directory / "source" / key
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(source.read_bytes())
            snapshot[key] = sha(source)
        provenance = self.folder / "provenance"
        provenance.mkdir()
        for name in ("pip.freeze", "s2prune.diff", "assets.json"):
            path = provenance / name
            path.write_text(name, encoding="utf-8")
            snapshot[name] = sha(path)
        put(directory / "snapshot.json", snapshot)
        put(directory / "request.json", dict(
            run_id=job, experiment=replay.EXPERIMENT, module=replay.MODULE, tag=replay.TAG,
            cwd=str(replay.E1), source=digest(snapshot), git="c" * 40, index=0, device="GPU-aaa",
            cmd=["taskset", "-c", "0-7", "/bin/python", "-B", "-u", *replay.command(self.path, self.manifest_sha)]))

        def write_receipt(mismatches):
            with gzip.open(output / replay.RAW_NAME, "wt", encoding="utf-8") as stream:
                json.dump(raw, stream)
            raw_path = output / replay.RAW_NAME
            summary = output / "summary.json"
            summary.unlink(missing_ok=True)
            put(summary, dict(
                schema=replay.SCHEMA, protocol_sha256=sha(protocol_path), requests=3, questions=2, repeats=9,
                mismatches=mismatches, artifact=dict(name=raw_path.name, bytes=raw_path.stat().st_size,
                                                     sha256=sha(raw_path)),
                graph=dict(routes={"long": 9}, eager_layouts=[], peak_device_bytes=10),
                peak_allocated=7, peak_reserved=8))
            closed = directory / "exit.json"
            closed.unlink(missing_ok=True)
            files = {p.relative_to(directory).as_posix(): [p.stat().st_size, sha(p)]
                     for p in directory.rglob("*") if p.is_file() and "source" not in p.relative_to(directory).parts}
            put(closed, dict(run_id=job, rc=0, conflict=False, peak=10, seconds=2, files=files))
            return sha(closed)

        exit_sha = write_receipt(0)
        with (patch.object(replay.residual, "JOBS", root),
              patch.object(replay, "RUNS", self.folder),
              patch.object(replay, "host_components", return_value=(None, replay.runner.HOST_SHA)),
              patch.object(replay, "checked_design", return_value=(self.panel, self.grouped)),
              patch.object(replay.accelerated, "proof", return_value=proof)):
            verified = replay.verify(job, exit_sha, self.path, self.manifest_sha)
            self.assertEqual(verified["source_sha256"], self.manifest["source_sha256"])
            self.assertEqual((verified["requests"], verified["questions"], verified["repeats"],
                              verified["mismatches"]), (3, 2, 9, 0))
            self.assertEqual(verified["exit_sha256"], exit_sha)
            self.path.unlink()
            archived = output / replay.REQUEST_NAME
            self.assertEqual(replay.verify(job, exit_sha, archived, self.manifest_sha), verified)
            repeat = raw["questions"][0]["paths"][0]["repeats"][1]
            repeat["result"]["raw_response"] = "No."
            with self.panel.load("view") as image:
                request = replay.freeze_request("view", "q1", image, self.panel.questions["q1"].prompt)
            repeat["sha256"] = HostRecord._capture(request, self.grouped["q1"][0]["path"], repeat["result"]).sha256
            with self.assertRaisesRegex(ValueError, "produced 1/9 replies different"):
                replay.verify(job, write_receipt(1), archived, self.manifest_sha)
            with self.assertRaisesRegex(ValueError, "accounting differs from raw"):
                replay.verify(job, write_receipt(0), archived, self.manifest_sha)
            source = Path(replay.__file__).resolve().relative_to(replay.ROOT)
            (directory / "source" / source).write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Launcher source differs"):
                replay.verify(job, write_receipt(1), archived, self.manifest_sha)


if __name__ == "__main__":
    unittest.main()
