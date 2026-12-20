from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from s0.capture import TRAIN_GRID
from s0.checkpoint import read_state
from s0.fit4096 import (
    Split, _evaluation_checkpoint, _restore_epoch, load_evaluation_head, run_training, validate_design,
)
from s0.geometry import Grid, WIDTH
from s0.head import HEADS, local_mean
from s0.metrics4096 import baselines, evaluate
from s0.recipe4096 import NormalizedS0Head, Recipe4096
from s0.records import read_json


FIXTURE = Recipe4096(
    train_views=2, design_views=2, smoke_views=2, category_count=1,
    batch_size=1, epochs=3, reference_epoch=2, extension_epochs=2, smoke_steps=3, checkpoint_interval=2,
)


def _split(name, *, labels=("visible", "normal")):
    coverage = torch.zeros(len(labels), TRAIN_GRID.n)
    for index, label in enumerate(labels):
        if label == "visible":
            coverage[index, [3, 191]] = torch.tensor([0.00001, 0.9])
    return Split.from_cache({
        "ids": [f"{name}-{index}" for index in range(len(labels))],
        "categories": ["example"] * len(labels),
        "visibility": labels,
        "rows": torch.randn(
            (len(labels), TRAIN_GRID.n, WIDTH), generator=torch.Generator().manual_seed(91),
            dtype=torch.bfloat16,
        ),
        "coverage": coverage,
        "sha256": ("a" if name == "train" else "b") * 64,
        "host_sha256": "c" * 64,
        "source_sha256": "d" * 64,
        "split_sha256": "e" * 64,
    }, len(labels))


class Fit4096Tests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="vtc-fit4096-")
        self.addCleanup(temp.cleanup)
        self.tmp_path = Path(temp.name)

    def test_full_order_and_learning_rate(self):
        config = Recipe4096()
        ids = tuple(str(index) for index in range(config.train_views))
        schedule = config.batches(ids, smoke=False)
        original_order = [
            index for batch in schedule[:config.steps_per_epoch] for index in batch
        ]
        assert sorted(original_order) == list(range(config.train_views))
        assert len(schedule) == 5120 and all(len(batch) == 16 for batch in schedule)
        assert schedule[:256] != schedule[256:512]
        reversed_ids = ids[::-1]
        reversed_schedule = config.batches(reversed_ids, smoke=False)
        assert [[ids[i] for i in batch] for batch in schedule] == [
            [reversed_ids[i] for i in batch] for batch in reversed_schedule
        ]
        assert len(config.batches(ids[:128], smoke=True)) == 80
        assert config.warmup_steps == 256 and config.resolved()["decay_steps"] == 4864
        rates = [config.learning_rate(step) for step in range(1, 5121)]
        assert rates[0] == 0 and rates[255] == 5e-4 and rates[-1] == 1e-5
        assert all(a < b for a, b in zip(rates[:255], rates[1:256]))
        assert all(a > b for a, b in zip(rates[255:-1], rates[256:]))
        adjusted = replace(config, batch_size=32, max_lr=1e-4)
        assert adjusted.updates == 2560 and adjusted.warmup_steps == 128
        assert adjusted.learning_rate(128) == 1e-4 and adjusted.learning_rate(2560) == 1e-5
        expanded = replace(config, train_views=8192)
        assert expanded.updates == 10240 and expanded.warmup_steps == 512

    def test_normalized_head_scores_and_gradients(self):
        for kind, parameters in zip(HEADS, [466177, 466049, 466049]):
            with self.subTest(kind=kind):
                grid = Grid(2, 3)
                generator = torch.Generator().manual_seed(42)
                original = torch.rand(grid.n, WIDTH, generator=generator, dtype=torch.bfloat16).requires_grad_()
                head = NormalizedS0Head(kind)
                assert sum(p.numel() for p in head.parameters()) == parameters
                before = original.detach().clone()
                x = head.norm(original.detach().float()).unsqueeze(0)
                if kind == "local":
                    manually = x[0, [1, 3, 4]].mean(dim=0)
                    assert torch.allclose(local_mean(x, grid)[0, 0], manually, atol=2e-7)
                    x = torch.cat((x, x - local_mean(x, grid)), dim=-1)
                if kind == "global":
                    x = torch.cat((x, x - x.mean(dim=1, keepdim=True)), dim=-1)
                score = head(original, grid)
                torch.testing.assert_close(score, head.mlp(x)[0, :, 0], rtol=1e-6, atol=1e-6)
                score.square().sum().backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
                assert head.norm.weight.grad.abs().sum() > 0
                assert torch.equal(original, before) and original.grad is None

    def test_disjoint_provenance_and_census(self):
        device = torch.device("cpu")
        train, design = _split("train"), _split("design")
        validate_design(train, design, 1)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            validate_design(train, replace(design, ids=train.ids), 1)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            validate_design(train, replace(design, provenance=design.provenance | {"split_sha256": "f" * 64}), 1)
        with self.assertRaisesRegex(ValueError, "cover both states"):
            validate_design(train, _split("design", labels=("visible", "visible")), 1)
        with self.assertRaisesRegex(ValueError, "both positive and negative"):
            run_training(
                self.tmp_path / "empty", _split("train", labels=("normal", "normal")), None,
                kind="pointwise", smoke=True, recipe=FIXTURE, device=device,
            )
        with self.assertRaisesRegex(ValueError, "does not match"):
            run_training(
                self.tmp_path / "smoke-design", train, design,
                kind="pointwise", smoke=True, recipe=FIXTURE, device=device,
            )

    def test_resume_same_weights_and_verify_tied_best_and_last(self):
        train, design = _split("train"), _split("design")
        device = torch.device("cpu")
        calls = []

        def tied_evaluate(logits, rows, coverage, categories, visibility):
            out = evaluate(logits, rows, coverage, categories, visibility)
            calls.append(out)
            return out | {"selection_score": 0.5}

        def start(name, **kwargs):
            with redirect_stdout(StringIO()):
                return run_training(
                    self.tmp_path / name, train, design, kind="global", smoke=False, device=device,
                    recipe=FIXTURE, evaluate=tied_evaluate, baselines=baselines, **kwargs,
                )

        continuous = start("continuous")
        interrupted = start("resumed", stop_at=1)
        assert interrupted["outcome"] == "paused"
        assert not (self.tmp_path / "resumed" / "summary.json").exists()
        resumed = start("resumed", resume=True)
        assert resumed["best"] == 1 and resumed["reference"] == 2 and resumed["last"] == 3
        assert set(resumed["replayed_epochs"]) == {"1", "2", "3"}
        assert len(calls) == 12
        assert resumed["schedule_sha256"] == continuous["schedule_sha256"]
        assert resumed["replayed_epochs"] == continuous["replayed_epochs"]
        uninterrupted_state, _ = read_state(self.tmp_path / "continuous", continuous["run_sha256"])
        resumed_state, _ = read_state(self.tmp_path / "resumed", resumed["run_sha256"])
        assert uninterrupted_state["losses"] == resumed_state["losses"]
        assert uninterrupted_state["gradient_norms"] == resumed_state["gradient_norms"]
        assert uninterrupted_state["scheduler"] == resumed_state["scheduler"]
        for key in resumed_state["head"]:
            torch.testing.assert_close(uninterrupted_state["head"][key], resumed_state["head"][key], rtol=0, atol=0)
        run = read_json(self.tmp_path / "resumed" / "run.json", resumed["run_sha256"])
        assert run["training_census"]["positive_cells"] == 2 and run["positive_weight"] == 20
        assert run["head"] == "global"
        for epoch in resumed["epochs"]:
            model = _restore_epoch(self.tmp_path / "resumed", resumed["run_sha256"], epoch, "global", device)
            assert model.training is False
            assert (self.tmp_path / "resumed" / epoch["validation"]["logits_file"]).stat().st_size == 2 * 576 * 4
        with self.assertRaisesRegex(ValueError, "complete matched real"):
            load_evaluation_head(
                self.tmp_path / "resumed", resumed["summary_sha256"], resumed["epochs"][0]["model"]["sha256"],
                kind="global", choice="best", source_sha256=run["train"]["source_sha256"],
                host_sha256=run["train"]["host_sha256"], device=device,
            )
        wrong_split = replace(train, provenance=train.provenance | {"sha256": "9" * 64})
        with self.assertRaisesRegex(ValueError, "differs from the frozen run"):
            run_training(
                self.tmp_path / "resumed", wrong_split, design, kind="global", smoke=False, device=device,
                recipe=FIXTURE, evaluate=tied_evaluate, baselines=baselines, resume=True,
            )
        record = resumed["epochs"][0]
        (self.tmp_path / "resumed" / record["model"]["file"]).write_bytes(b"wrong checkpoint")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            _restore_epoch(self.tmp_path / "resumed", resumed["run_sha256"], record, "global", device)

    def test_extension_preserves_primary_and_resumes_global_updates(self):
        train, design = _split("train"), _split("design")
        device = torch.device("cpu")

        def start(name, score=0.25, parent=None, **kwargs):
            def output(logits, rows, coverage, categories, visibility):
                return evaluate(logits, rows, coverage, categories, visibility) | {"selection_score": score}

            previous = {}
            if parent is not None:
                directory, digest = parent
                previous = {
                    "extend_from": self.tmp_path / directory, "parent_summary_sha256": digest,
                }
            with redirect_stdout(StringIO()):
                return run_training(
                    self.tmp_path / name, train, design, kind="pointwise", smoke=False, device=device,
                    recipe=FIXTURE, evaluate=output, baselines=baselines, **previous, **kwargs,
                )

        primary = start("primary")
        parent = ("primary", primary["summary_sha256"])
        primary_path = self.tmp_path / "primary" / "summary.json"
        original = primary_path.read_bytes()
        uninterrupted = start("uninterrupted", 0.5, parent)
        step = primary["final_step"] + 1
        paused = start("extension", 0.5, parent, stop_at=step)
        assert paused["step"] == step
        extended = start("extension", 0.5, parent, resume=True)
        assert extended["start_step"] == primary["final_step"] == 6
        assert extended["final_step"] == uninterrupted["final_step"] == 10
        assert extended["updates"] == 4
        assert [row["epoch"] for row in extended["train_epochs"]] == [4, 5]
        assert [row["epoch"] for row in extended["epochs"]] == [5]
        assert extended["last"] == 5 and set(extended["replayed_epochs"]) == {"5"}
        assert all(row["learning_rate"] == FIXTURE.final_lr for row in extended["train_epochs"])
        assert extended["replayed_epochs"] == uninterrupted["replayed_epochs"]
        state, _ = read_state(self.tmp_path / "extension", extended["run_sha256"])
        original_state, _ = read_state(self.tmp_path / "primary", primary["run_sha256"])
        assert state["losses"][:6] == original_state["losses"]
        assert all(value["step"] == 10 for value in state["optimizer"]["state"].values())
        assert torch.equal(state["rng"]["cpu"], original_state["rng"]["cpu"])
        assert extended["primary_best"]["epoch"] == primary["best"] == 1
        assert extended["extended_best"]["epoch"] == 5
        again = start("further", 0.5, ("extension", extended["summary_sha256"]))
        assert again["final_step"] == 14 and again["last"] == 7
        assert again["extended_best"] == extended["extended_best"]
        def resolved(name, output, choice):
            return _evaluation_checkpoint(
                self.tmp_path / name, output["summary_sha256"], choice, "pointwise",
                train.provenance["source_sha256"], train.provenance["host_sha256"], FIXTURE,
                require_cuda=False,
            )

        winner_root, winner_sha, winner_record = resolved("further", again, "extended_best")
        assert winner_root == self.tmp_path / "extension"
        assert winner_sha == extended["run_sha256"]
        assert winner_record["model"] == again["extended_best"]["model"]
        assert resolved("further", again, "last")[2]["epoch"] == 7
        assert _restore_epoch(winner_root, winner_sha, winner_record, "pointwise", device).training is False
        weaker = start("weaker", 0.125, parent)
        assert resolved("weaker", weaker, "extended_best")[2]["epoch"] == primary["best"]
        assert primary_path.read_bytes() == original
        with self.assertRaisesRegex(ValueError, "matches|mismatch"):
            start("wrong-digest", 0.5, ("primary", "0" * 64))
