from dataclasses import dataclass
from io import StringIO
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ivt.spec import BASELINE, E1, ROOT, digest, sha
from real_eval import registry
from real_eval.registry_receipts import (
    ARCHIVE, CATALOG_SHA, DESIGN_SHA, EXPERIMENTS, GRAPH_COUNTS, LOCK_SHA, REVISION,
    TIMING_SCHEMA, load_job,
)


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf-8")
    return sha(path)


def write(path, contents=b"stub bytes"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    return sha(path)


@dataclass
class Launcher:
    root: Path
    folder: Path
    request: dict
    snapshot: dict

    def close(self, rc=0, conflict=False):
        return save(self.folder / "exit.json",
                    dict(run_id=self.folder.name, rc=rc, conflict=conflict, peak=100,
                         seconds=10.0, end=self.request["start"] + 10,
                         files={p.relative_to(self.folder).as_posix(): [p.stat().st_size, sha(p)]
                                for p in self.folder.rglob("*") if p.is_file()
                                and "source" not in p.relative_to(self.folder).parts
                                and p.name != "exit.json"}))

    def open(self):
        return load_job(self.root, self.request["experiment"], self.folder.name)

    def check(self):
        return registry.standalone(self.root, self.open(), ())


class RealRegistryTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory(dir="/tmp")
        self.addCleanup(scratch.cleanup)
        self.temp = Path(scratch.name)
        self.root = self.temp / "run"
        self.count = 0
        self.pins = {name: write(self.root / "provenance" / name)
                     for name in ("pip.freeze", "s2prune.diff")}
        self.pins["assets.json"] = save(self.root / "provenance/assets.json", dict(model=BASELINE))

    def job(self, module, args=(), *, tag="test"):
        self.count += 1
        experiment = "E002" if module.startswith("diagnostics.") else "E001"
        run_id = f"20261220T160000Z-gpu41-{self.count:032x}"
        folder = self.root / experiment / "real-jobs" / run_id
        source = EXPERIMENTS[experiment] / (module.replace(".", "/") + ".py")
        snapshot = dict(self.pins)
        for path in set((E1 / "real_eval/job.py", source)):
            rel = path.relative_to(ROOT).as_posix()
            snapshot[rel] = write(folder / "source" / rel, rel.encode())
        save(folder / "snapshot.json", snapshot)
        save(folder / "request.json", request := dict(
            run_id=run_id, experiment=experiment, git="a" * 40, source=digest(snapshot), cwd=str(E1),
            tag=tag, index=1, device="GPU-1234abcd", start=1797782400.0 + 10 * self.count,
            module=module, cmd=["taskset", "-c", "16-23", "/python", "-B", "-u", "-m", module, *args]))
        for name in ("tracked.diff", "output.log", "monitor.csv"):
            write(folder / name)
        return Launcher(self.root, folder, request, snapshot)

    def test_quality_completion_requires_linked_outputs(self):
        job = self.job("real_eval.quality", ["--scope", "quick"])
        job.close()
        self.assertEqual(job.check()["status"], "incomplete")
        fp = write(job.folder / "output/answers.jsonl.gz")
        raw = dict(scope="quick", group="original", names=["private-test-view"], index=0, total=1,
                   edge=672, arms=["full"], projections=["last", "all"], cohort_sha256=DESIGN_SHA,
                   requests=2, outputs_sha256=fp)
        save(job.folder / "output/summary.json", raw)
        job.close()
        record = job.check()
        self.assertEqual(record["status"], "passed")
        self.assertEqual(record["acceptance"]["images"], 1)
        self.assertNotIn("private-test-view", json.dumps(record))
        write(job.folder / "output/answers.jsonl.gz", b"changed")
        with self.assertRaisesRegex(ValueError, "artifact mismatch"):
            job.check()

    def test_nonzero_and_deadline_survive_without_summary(self):
        job = self.job("real_eval.quality", ["--scope", "quick"])
        job.close(rc=1)
        self.assertEqual(job.check()["status"], "failed")
        save(job.folder / "output/deadline.json", {"error": "test cutoff"})
        job.close(rc=1)
        self.assertEqual(job.check()["status"], "incomplete")
        job.close(rc=1, conflict=True)
        self.assertEqual(job.check()["status"], "failed")

    def test_bank_manifest_is_bound_to_launcher_log(self):
        output = self.root / "E001/realbank/fixture"
        job = self.job("realbank.build", ["--output", str(output), "--category", "fixture"])
        job.close()
        self.assertEqual(job.check()["status"], "incomplete")
        archive = output / "fixture" / ARCHIVE
        fp = write(archive)
        data = dict(schema="realiad-e001-bank-v1", category="fixture", partition="train-bank",
                    revision=BASELINE, dataset_revision=REVISION, file=ARCHIVE,
                    methods=["AP192", "P61-160510", "merger-only"], sha256=fp,
                    bytes=archive.stat().st_size, source_catalog_sha256=CATALOG_SHA,
                    source_lock_sha256=LOCK_SHA, host_assets_sha256=self.pins["assets.json"])
        manifest = archive.with_name("bank.json")
        fp = save(manifest, data)
        write(job.folder / "output.log", f"fixture retained {fp}\n".encode())
        job.close()
        self.assertEqual(job.check()["status"], "passed")
        save(manifest, dict(data, extra="tampered"))
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            job.check()

    def test_diagnostic_views_and_graph_bind_to_frozen_pilot(self):
        calibration = "c" * 64
        pilot = self.job("diagnostics.runner", ["--calibration-sha256", calibration, "--scope", "quick"])
        protocol = dict(schema="real-iad-e002-interventions-v1", scope="quick",
                        cohort_sha256=DESIGN_SHA, calibration_sha256=calibration, sealed=False, index=0, total=1,
                        selectors=["uniform"], projection="last", s0=None, host_sha256="b" * 64,
                        names=["private-test-view"])
        fp = save(pilot.folder / "output/protocol.json", protocol)
        specs = []
        for name in ("plan.json.gz", "binary.json.gz"):
            path = pilot.folder / "output" / name
            specs.append(dict(name=name, sha256=write(path), bytes=path.stat().st_size))
        view = dict(view_id=protocol["names"][0], questions=1, initial=4, repeats=0, uncached=0, artifacts=specs)
        save(pilot.folder / "output/view-000.json", view)
        fp = save(pilot.folder / "output/summary.json", dict(protocol_sha256=fp, images=[view]))
        receipt = dict(run_id=pilot.folder.name, launcher_sha256=pilot.close(), summary=fp)
        pilot_record = pilot.check()
        self.assertNotIn("private-test-view", json.dumps(pilot_record))
        graph = self.job("diagnostics.graph_b1", ["--pilot-run", pilot.folder.name,
                                                "--calibration-sha256", calibration])
        source = (EXPERIMENTS["E002"] / "diagnostics/graph_b1.py").relative_to(ROOT).as_posix()
        data = dict(mode="graph", pilot=receipt, counts=GRAPH_COUNTS, exact_rows=sum(GRAPH_COUNTS.values()),
                    calibration_sha256=calibration, host_sha256=protocol["host_sha256"],
                    graph=dict(routes=dict(graph=sum(GRAPH_COUNTS.values())), captures=2),
                    code_sha256=graph.snapshot[source])
        save(graph.folder / "output/summary.json", data)
        graph.close()
        record = graph.check()
        registry.bind_inputs(self.root, [(graph.open(), record)], {pilot.folder.name: pilot_record})
        self.assertEqual(record["status"], "passed")
        self.assertEqual(record["parent_run_ids"], [pilot.folder.name])
        self.assertRaisesRegex(ValueError, "registered pilot receipt",
                               registry.bind_inputs, self.root, [(graph.open(), record)], {})
        # A different inference run must bind the exact successful graph receipt.
        other = self.job("diagnostics.runner", ["--calibration-sha256", calibration,
                                                "--scope", "quick", "--verified-graph"])
        adapter = str(Path(source).with_name("accelerated.py"))
        for rel in (source, adapter):
            other.snapshot[rel] = write(other.folder / "source" / rel, rel.encode())
        save(other.folder / "snapshot.json", other.snapshot)
        save(other.folder / "request.json", dict(other.request, source=digest(other.snapshot)))
        graph_ref = dict(job=graph.folder.name, engine_sha256=other.snapshot[source],
                         adapter_sha256=other.snapshot[adapter], exit_sha256=sha(graph.folder/"exit.json"),
                         validation_sha256=sha(graph.folder/"output/summary.json"))
        fp = save(other.folder / "output/protocol.json", dict(protocol, graph=graph_ref))
        for spec in specs:
            write(other.folder/"output"/spec["name"])
        save(other.folder / "output/view-000.json", view)
        save(other.folder / "output/summary.json", dict(protocol_sha256=fp, images=[view],
             graph=dict(routes=dict(graph=4), eager_layouts=[["binary", 52, 72]], peak_device_bytes=100)))
        other.close()
        result = other.check()
        self.assertRaisesRegex(ValueError, "registered exact validation",
                               registry.bind_inputs, self.root, [(other.open(), result)], {})
        registry.bind_inputs(self.root, [(other.open(), result)], {graph.folder.name: record})
        self.assertEqual(result["parent_run_ids"], [graph.folder.name])
        self.assertEqual(result["acceptance"]["eager_checks"], 1)

    def test_controls_bind_summary_to_prelock_and_code(self):
        locks = dict(panel_sha256="1" * 64, prelock_sha256="2" * 64, calibration_sha256="3" * 64)
        args = [part for k, value in locks.items() for part in ("--" + k.replace("_", "-"), value)]
        job = self.job("diagnostics.controls", args)
        path = job.folder / "output/protocol.json"
        source = (EXPERIMENTS["E002"] / "diagnostics/controls.py").relative_to(ROOT).as_posix()
        protocol = dict(schema="e002-review-full-controls-v1", scope="all",
                        cohort_sha256=locks["panel_sha256"], prelock_sha256=locks["prelock_sha256"],
                        calibration_sha256=locks["calibration_sha256"], controls_code_sha256=job.snapshot[source],
                        controls_sha256="4" * 64, host_sha256="5" * 64, arm="full", edge=672, projection="last",
                        index=0, total=1, names=["private-test-view"])
        summary = dict(protocol_sha256=save(path, protocol), requests=1,
                       outputs_sha256=write(job.folder / "output/answers.jsonl.gz"))
        save(job.folder / "output/summary.json", summary)
        job.close()
        self.assertEqual(job.check()["status"], "passed")
        summary["protocol_sha256"] = save(path, dict(protocol, prelock_sha256="6" * 64))
        save(job.folder / "output/summary.json", summary)
        job.close()
        with self.assertRaisesRegex(ValueError, "prelock_sha256"):
            job.check()

    def timing_plan(self, name, ident):
        path = self.root / "E001/time" / name
        unit = dict(id="0000", scope="cal", edge=672, shard=0, candidate="norm-3",
                    projection="last", suite="wall", lengths=[8], gpu=1)
        plan = dict(schema=registry.SCHEMA, id=ident * 32, created_at="2026-12-20T16:00:00+00:00",
                    run_root=str(self.root), retries=0, bank_root=None, units=[unit])
        fp = save(path / "plan.json", plan)
        return path, plan, unit, fp

    def timing_attempt(self, path, plan, unit, number, direction, *, clean):
        arms = []
        for role in registry.ROLES[direction]:
            tag = f"tw-{plan['id']}-{unit['id']}-{number}-{direction[0]}{role[0]}"
            job = self.job("real_eval.timing", ["cal", "norm-3", "last", direction, role], tag=tag)
            data = {k: unit[k] for k in registry.WAVE_FIELDS}
            data.update(schema=TIMING_SCHEMA, design_sha256=DESIGN_SHA, model=BASELINE,
                        dtype="bfloat16", attention="sdpa", tf32=False, batch=1,
                        direction=direction, role=role, timed=[{}], warm=[{}])
            fp = save(job.folder / "output/protocol.json", data)
            ticks = write(job.folder / "output/timing.jsonl.gz")
            save(job.folder / "output/health-8.json", dict(clean=clean))
            save(job.folder / "output/summary.json",
                 dict(schema=TIMING_SCHEMA, gpu=job.request["device"], protocol_sha256=fp,
                      rows=2, files={"timing.jsonl.gz": ticks}, clean={"8": clean}, affinity=[16]))
            job.close()
            log = path / "units" / f"{tag}.log"
            write(log, f"START {job.folder.name} {tag} 1 command\n".encode())
            arms.append(dict(role=role, tag=tag, returncode=0, log=str(log),
                             directory=str(job.folder / "output"), run_id=job.folder.name))
        attempt = dict(number=number, direction=direction, status="accepted" if clean else "failed",
                       finished_at="2026-12-20T16:01:00+00:00", arms=arms)
        accepted = dict(attempt=number, paths=[arm["directory"] for arm in arms],
                        device=["gpu41", job.request["device"]])
        return attempt, accepted

    def test_repair_wave_retains_failures_and_retries_without_duplicate_arms(self):
        path, plan, unit, fp = self.timing_plan("original", "a")
        forward, binding = self.timing_attempt(path, plan, unit, 1, "forward", clean=True)
        failure, _ = self.timing_attempt(path, plan, unit, 2, "reverse", clean=False)
        state = dict(plan_id=plan["id"], unit=unit, status="failed", attempts=[forward, failure],
                     accepted={"forward": binding})
        state_fp = save(path / "units/0000.json", state)
        child, repair, _, _ = self.timing_plan("repair", "b")
        repair.update(retries=1, parent=dict(path=str(path), plan_id=plan["id"], sha256=fp,
                                           state_sha256={"0000": state_fp}, extra_attempts=1))
        save(child / "plan.json", repair)
        rebound, reverse = self.timing_attempt(child, repair, unit, 3, "reverse", clean=True)
        save(child / "units/0000.json",
             dict(state, plan_id=repair["id"], status="complete", attempts=[forward, failure, rebound],
                  accepted={"forward": binding, "reverse": reverse}))
        waves, seen = {}, set()
        wave = registry.load_wave(child, self.root, waves)
        parent, parent_tables = registry.wave_record(self.root, wave.parent, seen)
        result, tables = registry.wave_record(self.root, wave, seen)
        self.assertEqual(parent["status"], "failed")
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["parent_run_ids"], [parent["run_id"]])
        self.assertEqual(len(seen), 6)
        failed = list(csv.DictReader(StringIO(next(iter(parent_tables.values())))))[2:]
        self.assertTrue(all(r["rc"] == "0" and r["pair_status"] == "failed" for r in failed))
        repaired = list(csv.DictReader(StringIO(next(iter(tables.values())))))
        self.assertEqual([r["prior_run_id"] for r in repaired], [r["run_id"] for r in failed])
        with self.assertRaisesRegex(ValueError, "duplicate timing arm"):
            registry.wave_record(self.root, wave, seen)

    def test_running_wave_is_refused_and_shard_limit_is_in_utf8_bytes(self):
        path, plan, unit, _ = self.timing_plan("active", "a")
        save(path / "units/0000.json",
             dict(plan_id=plan["id"], unit=unit, status="running", attempts=[], accepted={}))
        with self.assertRaisesRegex(ValueError, "active"):
            registry.load_wave(path, self.root, {})
        rows = [dict(run_id=str(i), reason="过滤" * 60) for i in range(5)]
        with patch.object(registry, "CSV_LIMIT", 1000):
            chunks = list(registry.csv_chunks(rows))
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.encode("utf-8")) <= 1000 for chunk in chunks))
        self.assertEqual([r["run_id"] for chunk in chunks for r in csv.DictReader(StringIO(chunk))],
                         [r["run_id"] for r in rows])


if __name__ == "__main__":
    unittest.main()
