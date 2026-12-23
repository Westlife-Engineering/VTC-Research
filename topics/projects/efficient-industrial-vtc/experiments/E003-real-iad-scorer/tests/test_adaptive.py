from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import torch

import adaptive
from s0.checkpoint import read_state
from s0.fit4096 import run_training
from s0.metrics4096 import baselines, evaluate
from s0.records import canonical, code_fingerprint, read_json, sha_file
from test_fit4096 import FIXTURE, _split


def synthetic_block(directory, through, sidecar, *, recipe, code, pinned_summary):
    start = max(0, int(directory.parent.name.partition("-")[2]) - 10) if through > 20 else 0
    head = directory.name
    best = {"pointwise": 8, "local": 35, "global": 40}[head]
    run = {
        "head": head, "train": {"sha256": "train"}, "design": {"sha256": "design"},
        "recipe": {}, "schedule_sha256": "schedule", "runtime": {}, "training_census": {},
        "positive_weight": 20,
    }
    run["parent"] = None if not start else {
        "directory": str(directory.parent.parent / f"epoch-{start:03}" / head),
        "summary_sha256": f"summary-{start}", "run_sha256": f"run-{start}",
        "state_sha256": f"state-{start}",
    }
    rows = [{"epoch": epoch, "train_loss": 1 / epoch} for epoch in range(start + 1, through + 1)]
    validations = []
    for epoch in range(1, 21) if not start else (through,):
        loss = 0.5 if epoch == best or (best == 8 and epoch == 12) else 1.0
        validations.append((sidecar if through == start + 5 else directory, {
            "epoch": epoch, "step": epoch * recipe.steps_per_epoch,
            "model": {"sha256": f"model-{epoch}"},
            "validation": {"loss": loss, "logits_sha256": f"logits-{epoch}"},
        }))
    return adaptive.Block(directory, f"run-{start + (10 if start else 20)}", run, rows, validations,
                          f"state-{through}", f"evidence-{through}",
                          None if through == start + 5 else f"summary-{through}")


class SyntheticWorker:
    def __init__(self):
        self.calls = []

    def fit(self, head, directory, previous, stop_step):
        self.calls.append(("fit", head, directory, stop_step))
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "run.json").touch()
        if stop_step is None:
            (directory / "summary.json").touch()
        else:
            (directory / "latest.json").write_bytes(canonical({"step": stop_step}))

    def replay(self, directory, out, through, summary_sha256=None):
        self.calls.append(("replay", directory.name, directory, through))
        out.mkdir(parents=True, exist_ok=True)
        if summary_sha256 is None:
            (out / "midpoint.json").touch()
        else:
            (out / "replay.json").write_bytes(canonical({
                "run_sha256": "run-20", "summary_sha256": summary_sha256, "epoch": through,
                "model": {"sha256": f"model-{through}"}, "logits_sha256": f"logits-{through}",
                "loss": 0.5 if through == 8 else 1.0,
            }))


class AdaptiveTests(TestCase):
    def test_live_gate_can_conclude_at_twenty_and_keep_earlier_tie(self):
        from valgate import cadence

        protocol = {"primary": {}, "train": "train", "design": "design", "code_sha256": code_fingerprint()}
        with TemporaryDirectory() as temp, patch.object(adaptive, "collect", synthetic_block):
            worker = SyntheticWorker()
            result = adaptive.schedule(Path(temp), protocol, worker, cadence)
            self.assertTrue(result["gate"]["stop"])
            self.assertEqual(result["epoch"], 20)
            self.assertEqual([result["selected"][head]["epoch"] for head in adaptive.HEADS], [8, 1, 1])
            self.assertEqual([call[-1] for call in worker.calls if call[0] == "fit"], [None] * 3)

    def test_common_cadence_bound_and_resume_with_midpoint_winner(self):
        recipe = adaptive.Recipe4096()
        calls = []

        def gate(history, previous_five):
            epochs = [tuple(history[head]["valid"]) for head in adaptive.HEADS]
            self.assertEqual(epochs, [epochs[0]] * 3)
            epoch = epochs[0][-1]
            self.assertEqual([len(history[h]["train"]) for h in adaptive.HEADS], [epoch] * 3)
            calls.append((epoch, previous_five))
            heads = {
                head: {"epoch": min(entry["valid"], key=lambda value: (entry["valid"][value], value))}
                for head, entry in history.items()
            }
            return {"stop": epoch == 40, "interval": 10 if epoch == 20 else 5, "heads": heads}

        protocol = {"primary": {}, "train": "train", "design": "design", "code_sha256": code_fingerprint()}
        with TemporaryDirectory() as temp, patch.object(adaptive, "collect", synthetic_block):
            root = Path(temp)
            worker = SyntheticWorker()
            paused = adaptive.schedule(root, protocol, worker, gate, through_epoch=35, recipe=recipe)
            self.assertEqual(paused, {"schema": adaptive.SCHEMA, "outcome": "budget-paused", "next_epoch": 40})
            self.assertFalse((root / "final.json").exists())
            self.assertEqual(calls, [(20, False), (30, False), (35, True)])
            self.assertEqual([call[-1] for call in worker.calls if call[0] == "fit"],
                             [None] * 6 + [35 * recipe.steps_per_epoch] * 3)
            paused_calls = len(worker.calls)
            result = adaptive.schedule(root, protocol, worker, gate, recipe=recipe)
            self.assertEqual(calls[3:], [(20, False), (30, False), (35, True), (40, True)])
            self.assertEqual([result["selected"][head]["epoch"] for head in adaptive.HEADS], [8, 35, 40])
            self.assertEqual([call[-1] for call in worker.calls[paused_calls:]], [None, None, None, 8])
            self.assertEqual(read_json(root / "final.json"), result)
            self.assertEqual(result["selected"]["local"]["model_directory"],
                             str(root / "observations" / "epoch-035" / "local"))
            adaptive.schedule(root, protocol, worker, gate, recipe=recipe)
            self.assertEqual(len(worker.calls), paused_calls + 4)

    def test_first_midpoint_can_be_terminal(self):
        def gate(history, previous_five):
            epoch = len(history["local"]["train"])
            return {"stop": epoch == 25, "interval": 5, "heads": {
                head: {"epoch": epoch} for head in adaptive.HEADS
            }}

        protocol = {"primary": {}, "train": "train", "design": "design", "code_sha256": code_fingerprint()}
        with TemporaryDirectory() as temp, patch.object(adaptive, "collect", synthetic_block):
            worker = SyntheticWorker()
            result = adaptive.schedule(Path(temp), protocol, worker, gate)
            self.assertEqual(result["epoch"], 25)
            self.assertTrue(all(row["summary_sha256"] is None for row in result["selected"].values()))
            self.assertFalse((Path(temp) / "fit" / "epoch-030" / "local" / "summary.json").exists())
            self.assertEqual([call[-1] for call in worker.calls if call[0] == "fit"], [None] * 3 + [6400] * 3)

    def test_real_fit_midpoint_sidecar_preserves_original_schedule(self):
        recipe = replace(FIXTURE, epochs=20, extension_epochs=10)
        device = torch.device("cpu")
        train, design = _split("train"), _split("design")
        code = code_fingerprint()

        with TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            root = Path(temp)
            primary, full, staged, sidecar = [root / name for name in ("primary", "full", "staged", "sidecar")]
            sidecar.mkdir()

            def fit(out, **kwargs):
                return run_training(
                    out, train, design, kind="pointwise", smoke=False, device=device,
                    recipe=recipe, evaluate=evaluate, baselines=baselines, **kwargs,
                )

            first = fit(primary)
            frozen = dict(extend_from=primary, parent_summary_sha256=first["summary_sha256"])
            uninterrupted = fit(full, **frozen)
            paused = fit(staged, **frozen, stop_at=25 * recipe.steps_per_epoch)
            before = sha_file(staged / "latest.json")
            adaptive.midpoint(staged, sidecar, 25, design, device, evaluate, recipe=recipe)
            self.assertEqual(sha_file(staged / "latest.json"), before)
            self.assertFalse((staged / "summary.json").exists())
            self.assertFalse(list(staged.glob("epoch-25-*.pt")))
            partial = adaptive.collect(staged, 25, sidecar, recipe=recipe, code=code)
            self.assertEqual(partial.state_sha256, paused["state_sha256"])
            self.assertEqual(partial.run["schedule_sha256"], uninterrupted["schedule_sha256"])
            self.assertEqual([row["epoch"] for row in partial.train], list(range(21, 26)))
            self.assertEqual(partial.validations[0][0], sidecar)
            uri = partial.validations[0][1]["model"]["file"]
            self.assertTrue((sidecar / uri).is_file())

            resumed = fit(staged, **frozen, resume=True)
            self.assertEqual(resumed["replayed_epochs"], uninterrupted["replayed_epochs"])
            staged_state, _ = read_state(staged, resumed["run_sha256"])
            full_state, _ = read_state(full, uninterrupted["run_sha256"])
            self.assertEqual(staged_state["scheduler"], full_state["scheduler"])
            self.assertEqual(staged_state["losses"], full_state["losses"])
            for key in staged_state["head"]:
                self.assertTrue(torch.equal(staged_state["head"][key], full_state["head"][key]))
            post = adaptive.collect(staged, 25, sidecar, recipe=recipe, code=code)
            self.assertEqual(post, partial)

            (sidecar / uri).write_bytes(b"altered")
            with self.assertRaisesRegex(ValueError, "digest-bound artifact"):
                adaptive.collect(staged, 25, sidecar, recipe=recipe, code=code)

    def test_fit_args_resume_same_ten_epoch_block(self):
        protocol = {"cache": "/cache", "train": "train", "design": "design"}
        previous = {"directory": "/primary", "summary_sha256": "pinned"}
        with TemporaryDirectory() as temp:
            path = Path(temp)
            first = adaptive.fit_args(protocol, "pointwise", path, previous, 6400)
            (path / "run.json").touch()
            resumed = adaptive.fit_args(protocol, "pointwise", path, previous)
            self.assertEqual(first[:-2], resumed[:-1])
            self.assertEqual(first[-2:], ["--stop-at", "6400"])
            self.assertEqual(resumed[-1], "--resume")


class IntervalAndLauncherTests(TestCase):
    def test_recover_fast_cadence_only_at_block_boundaries(self):
        def history(n):
            # An isolated late uptick does not shorten a fast-training block.
            valid = {i: 1./i for i in range(1, 21)}
            valid.update({k: 1./k for k in range(25, n+1, 5)})
            valid[n] += .03
            return {h: dict(train=[1.]*(n-5)+[.8]*5, valid=valid) for h in adaptive.HEADS}

        r = adaptive.training_interval(history(20))
        self.assertFalse(r["stop"])
        self.assertEqual(r["interval"], 10)
        a = history(20)
        a["global"]["train"][-5:] = [.999]*5
        self.assertEqual(adaptive.training_interval(a)["interval"], 5)
        self.assertEqual(adaptive.training_interval(history(25), previous_five=True)["interval"], 5)
        self.assertEqual(adaptive.training_interval(history(30), previous_five=True)["interval"], 10)

    def test_requires_clean_exit_despite_an_existing_result(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            worker = adaptive.GpuWorker(4, {}, root)
            job = worker.jobs/"example-run"
            job.mkdir()
            dest = root/"out"
            cmd = ["-m", "adaptive", "replay", "--out", str(dest)]
            request = dict(cmd=cmd, run_id=job.name, stage="adaptive")
            payload = dict(sha256="a"*64)
            (job/"request.json").write_bytes(canonical(request))
            (job/"output.log").write_bytes(canonical(payload))
            for name in ("snapshot.json", "tracked.diff", "monitor.csv", "pip.freeze"):
                (job/name).touch()
            files = {p.name: [p.stat().st_size, sha_file(p)] for p in job.iterdir()}
            with self.assertRaises(FileNotFoundError):
                worker.certify("adaptive", dest, payload)
            for rc, conflict in ((1, False), (0, True), (0, False)):
                (job/"exit.json").write_bytes(canonical(dict(run_id=job.name, rc=rc, conflict=conflict, files=files)))
                if rc or conflict:
                    with self.assertRaisesRegex(ValueError, "Failed"):
                        worker.certify("adaptive", dest, payload)
                else:
                    self.assertEqual(worker.certify("adaptive", dest, payload)["run_id"], job.name)
            (job/"output.log").write_bytes(canonical(dict(sha256="b"*64)))
            with self.assertRaisesRegex(ValueError, "changed"):
                worker.certify("adaptive", dest, payload)
