from dataclasses import replace
from importlib.metadata import distributions
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from s0.capture import TRAIN_GRID
from s0.checkpoint import evaluation_head, locked_run, read_state, write_state
from s0.cli import _runtime, parser
from s0.e001 import Question, answers_for_view, design_questions, host_components
from s0.geometry import MODEL_REVISION, WIDTH
from s0.head import S0Head
from s0.manifest import DATASET_REVISION
from s0.records import Archive, FIXTURE, Sources, canonical, real_sources, save_archive, sha_bytes
from s0.train import Recipe, fit, frequency_weight, learning_plans, smoke_plan
from test_train import cache, digest, manifest, training_views, view


class DiskTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.originals = self.root / "originals"
        self.originals.mkdir()
        rows = [view("a", visibility="visible"), view("b", "B"), view("design", role="design")]
        self.manifest = manifest(rows)
        paths = {}
        for record in rows:
            image = record.view_id
            mask = "mask-" + image if record.mask_sha256 else None
            for name in filter(None, (image, mask)):
                (self.originals / name).write_text(name)
            paths[record.view_id] = image, mask
        self.sources = Sources(self.manifest, paths, self.originals, digest("sources"), FIXTURE)

    def make_archive(self):
        target = self.root / "cache"
        sha = save_archive(
            target, self.sources, ("a", "b"), host_sha256=digest("host"),
            capture=lambda key, _, __: cache(self.manifest.views[key]),
        )
        return target, sha

    def test_archive_round_trip_and_reject_fixtures_in_real_mode(self):
        target, sha = self.make_archive()
        archive = Archive(target, self.sources, sha, fixture=True)
        archive.verify_originals(("a", "b"))
        record = archive("a")
        record.validate(self.manifest.views["a"], TRAIN_GRID)
        torch.testing.assert_close(record.rows, cache(self.manifest.views["a"]).rows)
        with self.assertRaisesRegex(ValueError, "real/fixture"):
            Archive(target, self.sources, sha)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            Archive(target, self.sources, digest("wrong"), fixture=True)
        with self.assertRaisesRegex(ValueError, "missing from archive"):
            archive.verify_originals(("missing",))
        with self.assertRaisesRegex(ValueError, "unavailable"):
            archive("design")

    def test_unverified_original_or_feature_tampering_is_rejected(self):
        target, sha = self.make_archive()
        archive = Archive(target, self.sources, sha, fixture=True)
        required = target / (digest("a") + ".safetensors")
        required.write_bytes(b"damaged data")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            archive("a")
        (self.originals / "mask-a").write_text("modified")
        with self.assertRaisesRegex(ValueError, "mask hash mismatch"):
            archive.verify_originals(("a",))
        within = self.originals / "design"
        within.unlink()
        elsewhere = self.root / "design"
        elsewhere.write_text("design")
        within.symlink_to(elsewhere)
        with self.assertRaisesRegex(ValueError, "escapes"):
            self.sources.image("design", "design")

    def test_incomplete_archive_has_no_readable_lock(self):
        target = self.root / "broken"

        def interrupt(key, _image, _mask):
            if key == "b":
                raise RuntimeError("capture interrupted")
            return cache(self.manifest.views[key])

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            save_archive(target, self.sources, ("a", "b"), host_sha256=digest("host"), capture=interrupt)
        self.assertFalse((target / "cache-lock.json").exists())
        with self.assertRaises(FileNotFoundError):
            Archive(target, self.sources, digest("not-created"), fixture=True)

    def test_cli_sources_reject_fixture_and_wrong_manifest_digest(self):
        path = self.root / "inputs.json"
        payload = canonical(dict(
            schema="e003-sources-v1", kind=FIXTURE, dataset_revision=DATASET_REVISION,
            model_revision=MODEL_REVISION, release_evidence="unit", training_categories=["A", "B"],
            held_out=["H"], views=[],
        ))
        path.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, "original Real-IAD"):
            real_sources(path, sha_bytes(payload), self.originals)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            real_sources(path, digest("wrong"), self.originals)
        args = parser().parse_args([
            "--manifest", "lock.json", "--manifest-sha256", digest("sources"), "--data-root",
            "root", "train", "--cache", "cache", "--cache-sha256", digest("cache"), "--mode",
            "small", "--head", "local", "--run", "run", "--resume", "--device", "cpu",
        ])
        self.assertTrue(args.resume)
        self.assertEqual(args.mode, "small")

    def test_learning_cache_cli_publishes_full_large_samples_with_small_weight_reference(self):
        checked = manifest(training_views())
        plans = learning_plans(checked, sizes=(6, 7))
        large = plans["large"]
        self.assertLess(set(large.weight_ids), set(large.sample_ids))
        paths = {}
        for key in large.sample_ids:
            record = checked.views[key]
            mask = "mask-" + key if record.mask_sha256 else None
            for name in filter(None, (key, mask)):
                (self.originals / name).write_text(name)
            paths[key] = key, mask
        sources = Sources(checked, paths, self.originals, digest("learning-source"), FIXTURE)
        target = self.root / "learning-cache"
        args = parser().parse_args([
            "--manifest", "unused.json", "--manifest-sha256", sources.sha256,
            "--data-root", str(self.originals), "cache", "--purpose", "learning",
            "--cache", str(target),
        ])
        host = SimpleNamespace(
            vi=torch.nn.Identity(), processor=SimpleNamespace(image_processor=object()),
            device=torch.device("cpu"),
        )
        seen = []

        def extract(manifest, view_id, role, image, mask, **kwargs):
            self.assertIs(manifest, checked)
            self.assertEqual(role, "train")
            self.assertEqual(image, self.originals / view_id)
            self.assertEqual(kwargs["device"], host.device)
            seen.append(view_id)
            return cache(checked.views[view_id])

        with patch("s0.cli.learning_plans", return_value=plans), patch(
            "s0.cli.host_components", return_value=(lambda: host, digest("host"))
        ), patch("s0.cli.capture_view", side_effect=extract):
            result = args.handler(args, sources)
        self.assertEqual(tuple(seen), large.sample_ids)
        self.assertEqual(result["views"], len(large.sample_ids))
        archive = Archive(target, sources, result["cache_sha256"], fixture=True)
        self.assertEqual(set(archive.entries), set(large.sample_ids))
        archive.verify_originals(plans["large-equal-steps"].sample_ids)

    def test_design_questions_are_hash_pinned_role_gated_and_label_free(self):
        path = self.root / "questions.json"
        good = dict(question_id="q", view_id="design", text="How many?", options=["1", "2"])
        for record, error in ((good, None), (dict(good, gold="B"), "undeclared"),
                              (dict(good, view_id="a"), "unavailable"), (dict(good, text=""), "nonempty")):
            payload = canonical(dict(schema="e003-questions-v1", source_sha256=self.sources.sha256,
                                     role="design", questions=[record]))
            path.write_bytes(payload)
            if error:
                with self.assertRaisesRegex(ValueError, error):
                    design_questions(path, sha_bytes(payload), self.sources)
            else:
                one, = design_questions(path, sha_bytes(payload), self.sources)
                self.assertEqual(one.prompt, "How many?\nA. 1\nB. 2\nAnswer with one option letter only.")


class ResumeTests(unittest.TestCase):
    def test_resume_fingerprint_ignores_runtime_vendored_import_paths(self):
        before = _runtime(torch.device("cpu"))
        with TemporaryDirectory() as root:
            dist = Path(root) / "unit_vendor-0.0.dist-info"
            dist.mkdir()
            (dist / "METADATA").write_text("Name: unit-vendor\nVersion: 0.0\n")
            with patch.object(sys, "path", [root, *sys.path]):
                self.assertIn("unit-vendor", {p.metadata.get("Name") for p in distributions()})
                self.assertEqual(_runtime(torch.device("cpu")), before)

    def test_cpu_resume_matches_uninterrupted_steps_and_weights(self):
        checked = manifest(training_views())
        loader = lambda key: cache(checked.views[key])
        plan = smoke_plan(checked, recipe=Recipe(batch_size=1, smoke_steps=6), size=6)
        weight = frequency_weight(checked, loader, plan)
        cpu = torch.device("cpu")
        with TemporaryDirectory() as tmp:
            run = Path(tmp) / "run"
            identity = dict(schema="e003-run-v1", kind=FIXTURE, mode="small", code="fixture")
            whole = fit(checked, loader, plan, weight, "pointwise", device=cpu)
            with locked_run(run, identity, resume=False) as run_sha:
                partial = fit(
                    checked, loader, plan, weight, "pointwise", device=cpu, stop_at=1,
                    on_step=lambda state: write_state(run, run_sha, state),
                )
                self.assertEqual(len(partial.step_losses), 1)
                with self.assertRaises(BlockingIOError):
                    with locked_run(run, identity, resume=True):
                        self.fail("second writer reached locked run")
            with self.assertRaisesRegex(ValueError, "differs"):
                with locked_run(run, dict(identity, code="changed"), resume=True):
                    self.fail("resumed from a changed run")
            with locked_run(run, identity, resume=True) as same:
                self.assertEqual(same, run_sha)
                state, state_sha = read_state(run, same)
                resumed = fit(checked, loader, plan, weight, "pointwise", device=cpu, resume=state)
                self.assertEqual(whole.step_losses, resumed.step_losses)
                for a, b in zip(whole.head.parameters(), resumed.head.parameters(), strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
                with self.assertRaisesRegex(ValueError, "real learning"):
                    evaluation_head(run, run_sha, state_sha, source_sha="fixture", host_sha="fixture", device=cpu)
                checkpoint, = run.glob("step-00001-*.pt")
                checkpoint.write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    read_state(run, run_sha)


class HostBridgeTests(unittest.TestCase):
    def test_host_fingerprint_rejects_revision_and_helper_substitution(self):
        folder = Path(__file__).resolve().parents[2] / "E001-lightweight-routing"
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
        from ivt import model, spec

        with patch.object(spec, "BASELINE", "different"):
            with self.assertRaisesRegex(ValueError, "revision"):
                host_components()
        with patch.object(model, "masked_forward", object()):
            with self.assertRaisesRegex(ValueError, "helpers"):
                host_components()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "provenance"
            folder.mkdir()
            provenance = folder / "assets.json"
            with patch.object(spec, "RUNS", root):
                provenance.write_text("fixture host provenance")
                host, first = host_components()
                provenance.write_text("changed fixture host provenance")
                _, second = host_components()
            self.assertIs(host, model.Host)
            self.assertNotEqual(first, second)

    def test_actual_e001_compaction_and_result_preserve_rows_and_original_positions(self):
        folder = Path(__file__).resolve().parents[2] / "E001-lightweight-routing"
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
        from ivt.model import Host, Prompt

        class CPUHost:
            compact = Host.compact
            result = Host.result
            device = torch.device("cpu")
            vtoken = 151655
            eos = {151643, 151645}

            def __init__(self):
                self.prompts = []
                self.answers = []
                self.tok = self

            def decode(self, ids, *, skip_special_tokens):
                return " A " if ids[0] == 33 else "A because..."

            def prepare(self, image, text, *, check):
                self.prompts.append(text)
                n = TRAIN_GRID.n
                query = torch.linspace(0, 1, n).reshape(n, 1).expand(n, WIDTH)
                tokens = torch.tensor([[8, 151652, *([self.vtoken] * n), 151653, 9]])
                mask = torch.ones_like(tokens)
                qpos = torch.arange(2, n + 2, dtype=torch.long)
                hidden = torch.zeros(1, n + 4, WIDTH)
                hidden[0, qpos] = query
                p = torch.arange(n + 4).reshape(1, 1, n + 4)
                pos = torch.cat((p, 2 * p + 4, 3 * p + 10))
                return Prompt(tokens, mask, pos, hidden, query, (24, 24), qpos, 0, {}, None,
                              [[1, 48, 48]], text)

            def options(self, _prompt, labels):
                return [33, 34]

            def answer(self, prompt, keep, projection, *, limit, check):
                hidden, mask, pos = self.compact(prompt, keep, check)
                self.answers.append((mask.shape[-1], projection, limit, check))
                logits = torch.zeros(40)
                logits[33] = 1
                return [33 if len(self.prompts) == 1 else 35, 151645], logits, pos

        host = CPUHost()
        head = S0Head("pointwise").eval()
        with torch.no_grad():
            for p in head.parameters():
                p.zero_()
            head.mlp[0].weight[0, 0] = 1
            head.mlp[-1].weight[0, 0] = 1
        q = Question("q1", "v", "How many?", ("1", "2"))
        second = replace(q, question_id="q2", text="Which count?")
        records = list(answers_for_view(host, head, object(), (q, second)))
        self.assertEqual(len(host.prompts), 2)
        self.assertEqual(host.answers, [(580, "last", 8, True), (196, "last", 8, True), (76, "last", 8, True)] * 2)
        self.assertEqual([r["answer"] for r in records], ["A"] * 3 + [None] * 3)
        self.assertEqual(len({r["visual_hash"] for r in records}), 1)
        self.assertEqual(records[1]["selected"], list(range(384, 576)))
        self.assertEqual(records[2]["selected"], list(range(504, 576)))
        self.assertEqual(records[1]["position_hash"], records[4]["position_hash"])
        self.assertEqual(records[2]["selected_sha"], records[5]["selected_sha"])
