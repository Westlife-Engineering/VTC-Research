from dataclasses import dataclass
from io import StringIO
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ivt.spec import BASELINE, E1, ROOT, digest, sha
from real_eval import registry, registry_receipts
from real_eval.registry_receipts import (
    ARCHIVE, AUX_CAL, AUX_HOST, AUX_NAMESPACES, CATALOG_SHA, DESIGN_SHA, EPOCH_ARMS, EPOCH_PROBE,
    EPOCH_SCHEMA, EXPERIMENTS, GRAPH_COUNTS, LOCK_SHA, RESIDUAL, RESIDUAL_DESIGN, RESIDUAL_DESIGN_SCHEMA,
    RESIDUAL_REPLAY, RESIDUAL_REPLAY_REQUESTS, RESIDUAL_REPLAY_SCHEMA, RESIDUAL_SCHEMA, REVISION, S0_FINAL,
    TIMING_SCHEMA, load_job, uri,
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
        namespace = AUX_NAMESPACES.get(module, experiment)
        run_id = f"20261220T160000Z-gpu41-{self.count:032x}"
        folder = self.root / namespace / "real-jobs" / run_id
        source = EXPERIMENTS[experiment] / (module.replace(".", "/") + ".py")
        snapshot = dict(self.pins)
        paths = {E1 / "real_eval/job.py", source}
        if module in AUX_NAMESPACES:
            paths.update(source.with_name(name) for name in ("editplan.py", "runner.py", "operators.py",
                                                           "graph_b1.py", "accelerated.py", "epoch_io.py", "residual.py"))
            e3 = E1.parent / "E003-real-iad-scorer"
            paths.update(e3 / name for name in ("valgate.py", "s0/fit4096.py", "s0/head.py"))
        if module in (RESIDUAL_DESIGN, RESIDUAL_REPLAY):
            paths.update(source.with_name(name) for name in
                         ("epoch_probe.py", "geometry.py", "host_records.py", "panel.py"))
        if module == RESIDUAL_REPLAY:
            paths.add(source.with_name("residual_design.py"))
            paths.update(e3 / name for name in ("s0/e001.py", "s0/records.py"))
        for path in paths:
            rel = path.relative_to(ROOT).as_posix()
            snapshot[rel] = write(folder / "source" / rel, rel.encode())
        save(folder / "snapshot.json", snapshot)
        save(folder / "request.json", request := dict(
            run_id=run_id, experiment=namespace, git="a" * 40, source=digest(snapshot), cwd=str(E1),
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

    def test_auxiliary_namespaces_and_failed_attempt_parent(self):
        residual = self.job(RESIDUAL, ["run", "local", "--verified-graph"], tag="quick-local")
        epoch = self.job(EPOCH_PROBE, ["run", "--first-pair", "4", "--last-pair", "5"], tag="pairs-04-05")
        residual.close(rc=1)
        epoch.close(rc=1, conflict=True)
        retry = self.job(EPOCH_PROBE, ["run", "--first-pair", "4", "--last-pair", "5"], tag="pairs-04-05")
        save(retry.folder / "output/protocol.json", {"partial": True})
        retry.close(rc=1)
        listing = self.temp / "explicit.runs"
        write(listing, (f"{residual.folder}/output\n{epoch.folder}\n{retry.folder} {epoch.folder.name}\n").encode())
        spec = registry.run_list(self.root, f"E002={listing}")
        out = self.temp / "stage"
        with patch.object(registry, "experiments", return_value={}):
            self.assertEqual(registry.preserve(self.root, out, spec, {}), (3, 0))
        run_dir = out / EXPERIMENTS["E002"].relative_to(ROOT) / "results/runs"
        rows = {path.stem: registry.read_object(path) for path in run_dir.glob("*.json")}
        self.assertTrue(all(row["experiment_id"] == "E002" and row["status"] == "failed" for row in rows.values()))
        self.assertEqual(rows[residual.folder.name]["acceptance"]["head"], "local")
        record = rows[retry.folder.name]
        self.assertEqual(record["acceptance"]["pairs"], [4, 5])
        self.assertEqual(record["parent_run_ids"], [epoch.folder.name])
        self.assertEqual(registry.hash_in(record, "output/protocol.json"), sha(retry.folder / "output/protocol.json"))
        write(listing, (epoch.folder.name + "\n").encode())
        self.assertEqual(registry.run_list(self.root, f"E002/epoch-design={listing}"),
                         {("E002/epoch-design", epoch.folder.name): ()})
        write(listing, (str(epoch.folder) + "\n").encode())
        with self.assertRaisesRegex(ValueError, "outside the explicit"):
            registry.run_list(self.root, f"E002/residual-design={listing}")

    def test_epoch_shard_uses_command_range_graph_and_linked_view_receipts(self):
        job = self.job(EPOCH_PROBE, ["run", "--first-pair", "4", "--last-pair", "5"], tag="pairs-04-05")
        diag = (EXPERIMENTS["E002"] / "diagnostics").relative_to(ROOT)
        graph = dict(job="20261220T160000Z-gpu41-" + "a" * 32, exit_sha256="b" * 64, validation_sha256="c" * 64,
                     engine_sha256=job.snapshot[str(diag / "graph_b1.py")],
                     adapter_sha256=job.snapshot[str(diag / "accelerated.py")])
        names = ["private-normal", "private-visible"]
        protocol = dict(schema=EPOCH_SCHEMA, pairs=[4, 5], scope="all", role="design", projection="last",
                        sealed=False, cohort_sha256=DESIGN_SHA, host_sha256=AUX_HOST, calibration_sha256=AUX_CAL,
                        threshold=-0.8750000298023224, band=0.0, final_sha256=S0_FINAL, names=names, graph=graph,
                        model_revision=BASELINE, dataset_revision=REVISION, edge=672, grid=[24, 24], repeats=3,
                        checkpoints={key: {} for key in registry.EPOCH_CHECKPOINTS}, arms=EPOCH_ARMS)
        protocol_path = job.folder / "output/protocol.json"
        views = []
        for i, view_id in enumerate(names):
            name = digest(view_id)[:32] + "-epoch.json.gz"
            path = job.folder / "output" / name
            artifact = dict(name=name, sha256=write(path), bytes=path.stat().st_size)
            view = dict(view_id=view_id, questions=3, initial=75, repeats=0, uncached=0, artifact=artifact)
            views.append(view)
            save(job.folder / "output" / f"view-{i:03d}.json", view)
        summary_path = job.folder / "output/summary.json"
        summary = dict(schema=EPOCH_SCHEMA, protocol_sha256=save(protocol_path, protocol), images=views,
                       graph=dict(routes=dict(graph=150), eager_layouts=[["binary", 52, 72]], peak_device_bytes=100),
                       peak_allocated=90, peak_reserved=100)
        save(summary_path, summary)
        job.close()
        record = job.check()
        self.assertEqual(record["status"], "passed")
        self.assertEqual(record["acceptance"]["counts"]["initial"], 150)
        self.assertEqual(record["acceptance"]["graph_proof"], graph)
        self.assertNotIn("private-normal", json.dumps(record))
        save(summary_path, dict(summary, protocol_sha256=save(protocol_path, dict(protocol, pairs=[5, 6]))))
        job.close()
        with self.assertRaisesRegex(ValueError, "epoch shard"):
            job.check()
        save(protocol_path, protocol)
        save(summary_path, summary)
        job.close()
        write(path, b"same-byte!")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            job.check()

    def test_residual_design_request_and_failed_attempt_identity(self):
        listing = self.temp / "rest.runs"
        job = self.job(RESIDUAL_DESIGN, ["run", "global", "15"], tag="rest-global-15")
        job.close(rc=1)
        write(listing, (job.folder.name + "\n").encode())
        self.assertEqual(registry.run_list(self.root, f"E002/residual-design={listing}"),
                         {("E002/residual-design", job.folder.name): ()})
        record = job.check()
        self.assertEqual((record["experiment_id"], record["status"]), ("E002", "failed"))
        scope = record["acceptance"]
        self.assertEqual((scope["role"], scope["scope"], scope["head"], scope["index"], scope["total"]),
                         ("design", "rest", "global", 15, 16))
        for head, index, tag in (("pointwise", "15", "rest-pointwise-15"),
                                 ("global", "16", "rest-global-16"),
                                 ("global", "15", "rest-local-15"),
                                 ("global", "015", "rest-global-15")):
            with self.subTest(head=head, index=index, tag=tag):
                invalid = self.job(RESIDUAL_DESIGN, ["run", head, index], tag=tag)
                invalid.close(rc=1)
                with self.assertRaisesRegex(ValueError, "invalid residual design launcher"):
                    invalid.check()

    def test_residual_design_shard_verifies_graph_outputs_and_wrong_arms(self):
        for head, part, view_count in (("local", 0, 12), ("global", 15, 10)):
            with self.subTest(head=head, part=part):
                launcher = self.job(RESIDUAL_DESIGN, ["run", head, str(part)], tag=f"rest-{head}-{part:02d}")
                folder = launcher.folder / "output"
                source = (EXPERIMENTS["E002"] / "diagnostics").relative_to(ROOT)
                graph = dict(job="20261220T160000Z-gpu41-" + "a" * 32, exit_sha256="b" * 64,
                             validation_sha256="c" * 64, engine_sha256=launcher.snapshot[str(source / "graph_b1.py")],
                             adapter_sha256=launcher.snapshot[str(source / "accelerated.py")])
                names = [f"private-rest-{i}" for i in range(view_count)]
                checkpoint = dict(head=head, epoch=4, choice="validation_best", end=140, final_sha256=S0_FINAL)
                protocol = dict(schema=RESIDUAL_DESIGN_SCHEMA, names=names, checkpoint=checkpoint, graph=graph,
                                editor_slot="s0", role="design", scope="rest", projection="last", index=part,
                                total=16, cohort_sha256=DESIGN_SHA, host_sha256=AUX_HOST, calibration_sha256=AUX_CAL,
                                threshold=-0.8750000298023224, band=0.0)
                views = []
                for i, name in enumerate(names):
                    kinds = ("plan", "binary", "type") if i == 0 else ("plan", "binary", "location", "type")
                    artifacts = []
                    for kind in kinds:
                        path = folder / f"{digest(name)[:32]}-{kind}.json.gz"
                        artifacts.append(dict(name=path.name, sha256=write(path), bytes=path.stat().st_size))
                    questions = len(kinds) - 1
                    view = dict(view_id=name, questions=questions, paths=4, initial=4 * questions,
                                repeats=3, uncached=4, artifacts=artifacts)
                    views.append(view)
                    save(folder / f"view-{i:03d}.json", view)
                summary = dict(schema=RESIDUAL_DESIGN_SCHEMA, images=views, peak_allocated=90, peak_reserved=100,
                               graph=dict(routes=dict(graph=15 * view_count - 4),
                                          eager_layouts=[["binary", 52, 72]], peak_device_bytes=100))

                def close(data):
                    protocol_sha = save(folder / "protocol.json", data)
                    save(folder / "summary.json", dict(summary, protocol_sha256=protocol_sha))
                    launcher.close()

                close(protocol)
                record = launcher.check()
                self.assertEqual(record["status"], "passed")
                self.assertEqual(record["acceptance"]["views"], view_count)
                self.assertEqual(record["acceptance"]["counts"]["questions"], 3 * view_count - 1)
                self.assertNotIn("private-rest", json.dumps(record))
                self.assertTrue(record["source_records"][0].endswith("/RESIDUAL-DESIGN.md"))
                for invalid, message in ((dict(protocol, index=part + 1), "residual design shard"),
                                         (dict(protocol, names=names[::-1]), "incomplete diagnostic panel"),
                                         (dict(protocol, graph=None), "runner backend mismatch"),
                                         (dict(protocol, checkpoint=dict(checkpoint, head="pointwise")),
                                          "checkpoint")):
                    close(invalid)
                    with self.assertRaisesRegex(ValueError, message):
                        launcher.check()
                close(protocol)
                write(path, b"same bytes")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    launcher.check()

    def test_residual_binds_original_fit_and_replay(self):
        launcher = self.job(RESIDUAL, ["run", "local"], tag="quick-local")
        formal = self.root / "E003/real-s0/formal"
        fit_path = formal / "epoch-020/local/summary.json"
        fit_sha = save(fit_path, dict(last=20, outcome="passed", run_sha256="a" * 64))
        winner = dict(epoch=4, loss=0.125, model_sha256="b" * 64, summary_sha256=fit_sha,
                      run_sha256="a" * 64, directory=str(fit_path.parent))
        replay = dict(job="E003-replay", exit_sha256="c" * 64)
        final_sha = save(formal / "final.json", dict(schema="real-iad-s0-validation-v2", epoch=140, extend=False,
                                                     next_epoch=None, replay=replay, heads={"local": {"validation_best": winner}}))
        known = {replay["job"]: dict(experiment_id="E003", kind="replay", status="passed",
                    evidence=[dict(uri="ssh://gpu41/replay/exit.json", sha256=replay["exit_sha256"])]),
                 "E003-fit": dict(experiment_id="E003", kind="evaluation", status="passed",
                    evidence=[dict(uri=uri(fit_path), sha256=fit_sha)])}
        checkpoint = {key: winner[key] for key in ("epoch", "loss", "model_sha256", "summary_sha256")}
        checkpoint.update(head="local", end=140, choice="validation_best", final_sha256=S0_FINAL, replay=replay)
        names = [f"view-{index}" for index in range(8)]
        protocol = dict(names=names, checkpoint=checkpoint, editor_slot="s0", schema=RESIDUAL_SCHEMA,
                        role="design", scope="quick", projection="last", cohort_sha256=DESIGN_SHA,
                        host_sha256=AUX_HOST, calibration_sha256=AUX_CAL, threshold=-0.8750000298023224, band=0.0,
                        graph=None)
        folder = launcher.folder / "output"
        views = []
        for index, name in enumerate(names):
            artifacts = []
            for kind in ("plan", "binary", "location", "type"):
                path = folder / f"{digest(name)[:32]}-{kind}.json.gz"
                artifacts.append(dict(name=path.name, sha256=write(path), bytes=path.stat().st_size))
            view = dict(view_id=name, questions=3, paths=4, initial=12, repeats=3, uncached=4, artifacts=artifacts)
            views.append(view)
            save(folder / f"view-{index:03d}.json", view)
        save(folder / "summary.json", dict(protocol_sha256=save(folder / "protocol.json", protocol),
             schema=RESIDUAL_SCHEMA, images=views, peak_allocated=90, peak_reserved=100, graph=None))
        launcher.close()
        job, record = launcher.open(), launcher.check()
        self.assertEqual(record["status"], "passed")
        parents = set()
        with patch.object(registry, "S0_FINAL", final_sha):
            registry.bind_auxiliary_s0(self.root, job, record, known, parents)
            self.assertEqual(parents, {replay["job"], "E003-fit"})
            rest = self.job(RESIDUAL_DESIGN, ["run", "local", "0"], tag="rest-local-00")
            rest.close()
            registry.bind_auxiliary_s0(self.root, rest.open(), record, known, rest_parents := set())
            self.assertEqual(rest_parents, parents)
            with self.assertRaisesRegex(ValueError, "registered fit"):
                registry.bind_auxiliary_s0(self.root, job, record, {replay["job"]: known[replay["job"]]}, set())
            record["acceptance"]["checkpoint"]["model_sha256"] = "e" * 64
            with self.assertRaisesRegex(ValueError, "frozen local winner"):
                registry.bind_auxiliary_s0(self.root, job, record, known, set())

    def test_residual_cross_replay_checks_receipts_and_classifies_mismatches(self):
        calibration = save(self.root / "E002/calibration.json", {"sources": []})
        source_digest = "a" * 64
        request_path = self.temp / "original.json"
        rows = []
        for offset in (0, 1):
            keep = list(range(offset, offset + 72))
            rows.append(dict(question_id="private-question", path="r-" + digest(keep), keep=keep,
                             expected_sha256="b" * 64))
        manifest = dict(schema=RESIDUAL_REPLAY_REQUESTS, design_sha256=DESIGN_SHA, source_sha256=source_digest,
                        rows=rows)
        requests_digest = save(request_path, manifest)
        launcher = self.job(RESIDUAL_REPLAY, ["run", "--requests", str(request_path), "--sha256", requests_digest],
                            tag="cross-replay")
        folder = launcher.folder / "output"
        write(folder / "requests.json", request_path.read_bytes())
        request_path.unlink()
        source = (EXPERIMENTS["E002"] / "diagnostics").relative_to(ROOT)
        graph = dict(job="20261220T160000Z-gpu41-" + "a" * 32, exit_sha256="b" * 64, validation_sha256="c" * 64,
                     engine_sha256=launcher.snapshot[str(source / "graph_b1.py")],
                     adapter_sha256=launcher.snapshot[str(source / "accelerated.py")])
        known = {graph["job"]: dict(experiment_id="E002", status="passed",
                    evaluator_revision=registry.source_for("E002", "diagnostics/graph_b1.py") + "@sha256:" + graph["engine_sha256"],
                    acceptance=dict(mode="graph", host_sha256=AUX_HOST, calibration_sha256=calibration),
                    evidence=[dict(uri="ssh://gpu41/graph/exit.json", sha256=graph["exit_sha256"]),
                              dict(uri="ssh://gpu41/graph/output/summary.json", sha256=graph["validation_sha256"])])}
        protocol = dict(schema=RESIDUAL_REPLAY_SCHEMA, role="design", scope="cross-replay", sealed=False,
                        cohort_sha256=DESIGN_SHA, host_sha256=AUX_HOST, calibration_sha256=calibration,
                        projection="last", edge=672, grid=[24, 24], requests_sha256=requests_digest,
                        source_sha256=source_digest, repeats=3, graph=graph)
        archive = folder / "replays.json.gz"
        artifact = dict(name=archive.name, sha256=write(archive), bytes=archive.stat().st_size)
        summary = dict(schema=RESIDUAL_REPLAY_SCHEMA, requests=2, questions=1, repeats=6, mismatches=0,
                       artifact=artifact, peak_allocated=90, peak_reserved=100,
                       graph=dict(routes={"graph": 4, "priming": 2}, eager_layouts=[["binary", 52, 72]],
                                  peak_device_bytes=100))

        def close(plan, result):
            protocol_sha = save(folder / "protocol.json", plan)
            save(folder / "summary.json", dict(result, protocol_sha256=protocol_sha))
            launcher.close()

        with patch.object(registry_receipts, "AUX_CAL", calibration):
            close(protocol, summary)
            record = launcher.check()
            self.assertEqual(record["status"], "passed")
            registry.bind_inputs(self.root, [(launcher.open(), record)], known)
            self.assertEqual(record["parent_run_ids"], [graph["job"]])
            self.assertEqual(registry.hash_in(record, "output/requests.json"), requests_digest)
            self.assertEqual(registry.hash_in(record, "output/replays.json.gz"), artifact["sha256"])
            self.assertNotIn("private-question", json.dumps(record))

            eager = dict(summary, graph=dict(routes={"unsupported": 6}, eager_layouts=[], peak_device_bytes=100))
            close(protocol, eager)
            self.assertEqual(launcher.check()["status"], "passed")
            close(protocol, dict(eager, mismatches=1))
            failed = launcher.check()
            self.assertEqual((failed["status"], failed["acceptance"]["rc"], failed["acceptance"]["mismatches"]),
                             ("failed", 0, 1))
            self.assertEqual(registry.hash_in(failed, "output/replays.json.gz"), artifact["sha256"])

            close(protocol, dict(summary, repeats=7))
            with self.assertRaisesRegex(ValueError, "invalid cross-replay completion counts"):
                launcher.check()
            close(dict(protocol, source_sha256="e" * 64), summary)
            with self.assertRaisesRegex(ValueError, "cross-replay request source differs"):
                launcher.check()
            close(protocol, summary)
            write(archive, b"same bytes")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                launcher.check()

    def test_residual_cross_replay_requires_absolute_request_path(self):
        launcher = self.job(RESIDUAL_REPLAY, ["run", "--requests", "relative.json", "--sha256", "a" * 64],
                            tag="cross-replay")
        launcher.close(rc=1)
        with self.assertRaisesRegex(ValueError, "invalid cross-replay launcher request"):
            launcher.check()

    def test_intervention_binds_pointwise_fit_and_replay(self):
        formal = self.root / "E003/real-s0/formal"
        path = formal / "epoch-020/pointwise/summary.json"
        fit = save(path, dict(last=20, outcome="passed", run_sha256="a"*64))
        winner = dict(epoch=4, loss=.17, model_sha256="b"*64, summary_sha256=fit,
                      run_sha256="a"*64, directory=str(path.parent))
        replay = dict(job="one-replay", exit_sha256="c"*64)
        final = save(formal/"final.json", dict(schema="real-iad-s0-validation-v2", epoch=140, extend=False,
                     next_epoch=None, replay=replay, heads={"pointwise": {"validation_best": winner}}))
        known = {replay["job"]: dict(experiment_id="E003", kind="replay", status="passed",
                    evidence=[dict(uri="ssh://gpu41/replay/exit.json", sha256=replay["exit_sha256"])]),
                 "one-fit": dict(experiment_id="E003", kind="evaluation", status="passed",
                    evidence=[dict(uri=uri(path), sha256=fit)])}
        cp = dict(winner, head="pointwise", end=140, choice="validation_best", final_sha256=final, replay=replay)
        record = dict(status="passed", acceptance=dict(selectors=["s0"], s0=cp, final_sha256=final),
                      parent_run_ids=[], evidence=[])
        with patch.object(registry, "S0_FINAL", final):
            job = type("Run", (), dict(module="diagnostics.runner", request={"cmd": []}))()
            registry.bind_inputs(self.root, [(job, record)], known)
            self.assertEqual(record["parent_run_ids"], ["one-fit", "one-replay"])
            cp["epoch"] = 7
            with self.assertRaisesRegex(ValueError, "primary S0 winner"):
                registry.bind_inputs(self.root, [(job, record)], known)
            record["acceptance"]["selectors"] = ["uniform"]
            with self.assertRaisesRegex(ValueError, "selection and evidence"):
                registry.bind_inputs(self.root, [(job, record)], known)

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
