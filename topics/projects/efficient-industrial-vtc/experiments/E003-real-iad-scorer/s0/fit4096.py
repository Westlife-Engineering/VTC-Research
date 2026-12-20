"""Train, select, and restore one frozen-merger S0 head under the revised recipe."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from io import BytesIO
import math
import os
from pathlib import Path
import socket
import sys
import time

import torch

from .capture import TRAIN_GRID
from .checkpoint import locked_run, read_state, write_state
from .geometry import MODEL_REVISION, WIDTH
from .head import HEADS, mask_loss
from .manifest import DATASET_REVISION, ELIGIBLE, is_digest
from .recipe4096 import NormalizedS0Head, Recipe4096
from .records import atomic_bytes, canonical, code_fingerprint, read_json, read_locked, sha_bytes


SCHEMA = "e003-s0-fit4096-v1"
PROVENANCE = ("sha256", "host_sha256", "source_sha256", "split_sha256")


@dataclass(frozen=True)
class Split:
    ids: tuple[str, ...]
    categories: tuple[str, ...]
    visibility: tuple[str, ...]
    rows: torch.Tensor
    coverage: torch.Tensor
    provenance: dict[str, str]

    @classmethod
    def from_cache(cls, cache: dict, count: int):
        ids, categories, visibility = (
            tuple(cache[key]) for key in ("ids", "categories", "visibility")
        )
        rows, coverage = cache["rows"], cache["coverage"]
        provenance = {key: cache[key] for key in PROVENANCE}
        if (
            len(ids) != count
            or len(set(ids)) != count
            or len(categories) != count
            or len(visibility) != count
            or not all(isinstance(value, str) and value.strip() for value in ids + categories)
            or not set(visibility).issubset(ELIGIBLE)
            or any(not is_digest(value) for value in provenance.values())
            or rows.shape != (count, TRAIN_GRID.n, WIDTH)
            or rows.device.type != "cpu"
            or rows.dtype != torch.bfloat16
            or rows.requires_grad
            or coverage.shape != (count, TRAIN_GRID.n)
            or coverage.device.type != "cpu"
            or coverage.dtype != torch.float32
            or coverage.requires_grad
            or not torch.isfinite(coverage).all()
            or (coverage < 0).any()
            or (coverage > 1).any()
        ):
            raise ValueError("incompatible frozen merger cache, metadata, or mask coverage")
        visible = torch.tensor([value == "visible" for value in visibility])
        if not torch.equal((coverage > 0).any(dim=1), visible):
            raise ValueError("mask coverage disagrees with reviewed view visibility")
        return cls(ids, categories, visibility, rows, coverage, provenance)

    def census(self):
        strata = Counter(zip(self.categories, self.visibility))
        positive = int(torch.count_nonzero(self.coverage))
        return {
            "views": len(self.ids),
            "positive_cells": positive,
            "negative_cells": self.coverage.numel() - positive,
            "strata": [
                {"category": category, "visibility": visibility, "views": count}
                for (category, visibility), count in sorted(strata.items())
            ],
        }


def validate_design(train: Split, design: Split, category_count: int):
    if (
        any(train.provenance[key] != design.provenance[key] for key in PROVENANCE[1:])
        or train.provenance["sha256"] == design.provenance["sha256"]
        or not set(train.ids).isdisjoint(design.ids)
        or len(set(train.categories)) != category_count
        or set(train.categories) != set(design.categories)
        or not {
            (category, label) for category in train.categories for label in ("normal", "visible")
        }.issubset(zip(design.categories, design.visibility))
    ):
        raise ValueError("design must be disjoint, use the same frozen split, and cover both states in every class")


def _configure(device: torch.device):
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    result = {
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "device_type": device.type,
        "deterministic": True,
        "tf32": False,
    }
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in {":4096:8", ":16:8"}:
            raise ValueError("CUDA deterministic training requires CUBLAS_WORKSPACE_CONFIG")
        result.update(
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            model=torch.cuda.get_device_name(device),
            capability=list(torch.cuda.get_device_capability(device)),
            cublas_workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        )
    return result


def _reset_memory(device):
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _memory(device):
    if device.type == "cuda":
        return {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        }
    return {"peak_allocated_bytes": 0, "peak_reserved_bytes": 0}


def _max_memory(first, second):
    return {key: max(first.get(key, 0), value) for key, value in second.items()}


def _publish(path: Path, payload: bytes):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"immutable run artifact differs: {path}")
    else:
        atomic_bytes(path, payload)
    return sha_bytes(payload)


def _event(root: Path, event: str, **details):
    payload = canonical({"at_utc": datetime.now(timezone.utc).isoformat(), "event": event, **details})
    with (root / "events.jsonl").open("ab") as stream:
        stream.write(payload)
    print(payload.decode(), end="", flush=True)


def _model(root, run_sha, step, epoch, head):
    stream = BytesIO()
    torch.save(
        {"run_sha256": run_sha, "step": step, "epoch": epoch, "head": head.state_dict()},
        stream,
    )
    payload = stream.getvalue()
    digest = sha_bytes(payload)
    filename = f"epoch-{epoch:02d}-{digest}.pt"
    _publish(root / filename, payload)
    return {"file": filename, "sha256": digest}


def _restore_epoch(root, run_sha, record, kind, device):
    epoch, step = record["epoch"], record["step"]
    digest = record["model"]["sha256"]
    basename = f"epoch-{epoch:02d}-{digest}.pt"
    if not is_digest(digest) or record["model"]["file"] != basename:
        raise ValueError("invalid epoch model reference")
    payload = read_locked(root / basename, digest)
    state = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if (
        set(state) != {"run_sha256", "step", "epoch", "head"}
        or (state["run_sha256"], state["step"], state["epoch"]) != (run_sha, step, epoch)
    ):
        raise ValueError("epoch model belongs to another run or update")
    head = _new_head(kind).to(device)
    head.load_state_dict(state["head"], strict=True)
    if any(not torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError("nonfinite epoch model parameters")
    return head.eval()


def _evaluation_checkpoint(
    root, summary_sha256, choice, kind, source_sha256, host_sha256, recipe, *, require_cuda,
):
    if choice not in {"reference", "best", "last", "extended_best"}:
        raise ValueError("unknown verified S0 model choice")
    selected = None
    visited = set()
    while True:
        summary = read_json(root / "summary.json", summary_sha256)
        run_sha = summary["run_sha256"]
        run = read_json(root / "run.json", run_sha)
        primary = run["mode"] == "train"
        expected_epochs = recipe.epochs if primary else recipe.extension_epochs
        if (
            run_sha in visited
            or run["schema"] != SCHEMA
            or run["mode"] not in {"train", "extension"}
            or (require_cuda and run["runtime"]["device_type"] != "cuda")
            or run["recipe"] != recipe.resolved()
            or run["head"] != kind
            or run["model_revision"] != MODEL_REVISION
            or run["dataset_revision"] != DATASET_REVISION
            or run["train"]["source_sha256"] != source_sha256
            or run["train"]["host_sha256"] != host_sha256
            or summary["outcome"] != "passed"
            or len(summary["epochs"]) != (recipe.epochs if primary else 1)
            or summary["updates"] != expected_epochs * recipe.steps_per_epoch
            or summary["last"] != run["start_epoch"] + expected_epochs
            or summary["final_step"] != summary["last"] * recipe.steps_per_epoch
        ):
            raise ValueError("host evaluation requires a complete matched real S0 run")
        visited.add(run_sha)
        if choice != "extended_best":
            break
        if selected is None:
            if primary:
                raise ValueError("extended_best requires the last completed extension summary")
            selected = summary["extended_best"]
        if run_sha == selected["run_sha256"]:
            choice = "best" if primary else "last"
            break
        parent = run["parent"]
        if parent is None:
            raise ValueError("the cumulative winner is absent from the pinned predecessor chain")
        root, summary_sha256 = Path(parent["directory"]), parent["summary_sha256"]

    if not primary and choice != "last":
        raise ValueError("a complete extension directly exposes its verified last epoch")
    record = next((row for row in summary["epochs"] if row["epoch"] == summary[choice]), None)
    if (
        record is None
        or summary["replayed_epochs"].get(str(record["epoch"])) != record["validation"]["logits_sha256"]
        or (selected is not None and (
            record["epoch"] != selected["epoch"]
            or record["model"] != selected["model"]
            or root.resolve() != Path(selected["directory"]).resolve()
            or record["validation"]["metrics"]["selection_score"] != selected["selection_score"]
        ))
    ):
        raise ValueError("evaluation head must match its verified epoch in the pinned run")
    return root, run_sha, record


def load_evaluation_head(
    root: Path, summary_sha256: str, checkpoint_sha256: str, *,
    kind: str, choice: str, source_sha256: str, host_sha256: str, device: torch.device,
) -> NormalizedS0Head:
    """Load a verified primary checkpoint, extension endpoint, or cumulative winner."""
    model_root, run_sha, record = _evaluation_checkpoint(
        root, summary_sha256, choice, kind, source_sha256, host_sha256, Recipe4096(), require_cuda=True,
    )
    if record["model"]["sha256"] != checkpoint_sha256:
        raise ValueError("evaluation head requires the independently pinned checkpoint SHA-256")
    return _restore_epoch(model_root, run_sha, record, kind, device)


def _new_head(kind, seed=42):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return NormalizedS0Head(kind).float()


def _optimizer(head, recipe):
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=recipe.max_lr, weight_decay=recipe.weight_decay, foreach=False, fused=False,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda completed: recipe.learning_rate(min(completed + 1, recipe.updates)) / recipe.max_lr,
    )
    return optimizer, scheduler


def _rng_state(device):
    return {
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def _restore_training(
    root, run_sha, head, optimizer, scheduler, recipe, target, *, mode, start_epoch, device,
):
    state, digest = read_state(root, run_sha)
    done = len(state["losses"])
    if (
        not 1 <= done <= target
        or len(state["gradient_norms"]) != done
        or not all(map(math.isfinite, state["losses"]))
        or not all(map(math.isfinite, state["gradient_norms"]))
    ):
        raise ValueError("checkpoint updates are outside the requested schedule")
    epochs = [] if mode == "smoke" else list(range(start_epoch + 1, done // recipe.steps_per_epoch + 1))
    validations = epochs
    if mode == "extension":
        final_epoch = start_epoch + recipe.extension_epochs
        validations = [final_epoch] if final_epoch in epochs else []
    if (
        [row["epoch"] for row in state["train_epochs"]] != epochs
        or [row["epoch"] for row in state["epochs"]] != validations
    ):
        raise ValueError("checkpoint does not contain every completed validation epoch")
    head.load_state_dict(state["head"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    expected_lr = recipe.learning_rate(min(done + 1, recipe.updates))
    if (
        scheduler.last_epoch != done
        or len(optimizer.param_groups) != 1
        or not math.isclose(optimizer.param_groups[0]["lr"], expected_lr, rel_tol=1e-14)
        or not math.isclose(scheduler.get_last_lr()[0], expected_lr, rel_tol=1e-14)
        or optimizer.param_groups[0]["weight_decay"] != recipe.weight_decay
        or any(not torch.isfinite(p).all() for p in head.parameters())
        or len(optimizer.state) != sum(1 for _ in head.parameters())
        or any(
            entry["step"].item() != done
            or not torch.isfinite(entry["exp_avg"]).all()
            or not torch.isfinite(entry["exp_avg_sq"]).all()
            for entry in optimizer.state.values()
        )
    ):
        raise ValueError("checkpoint optimizer, scheduler, or parameters disagree with the frozen update")
    rng = state["rng"]
    torch.set_rng_state(rng["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)
    return state, digest


def _continuation_parent(parent, summary_sha, recipe, train, design, kind, runtime, code):
    """Bind an extension to a verified preceding endpoint and its original primary run."""
    summary = read_json(parent / "summary.json", summary_sha)
    run_sha = summary["run_sha256"]
    run = read_json(parent / "run.json", run_sha)
    mode = run["mode"]
    last_epoch = summary["last"]
    start_epoch = run["start_epoch"]
    expected_epoch = recipe.epochs if mode == "train" else start_epoch + recipe.extension_epochs
    if (
        run["schema"] != SCHEMA
        or mode not in {"train", "extension"}
        or (mode == "train" and run["adjustment_reason"] is not None)
        or run["recipe"] != recipe.resolved()
        or run["head"] != kind
        or run["train"] != train.provenance
        or run["design"] != design.provenance
        or run["runtime"] != runtime
        or run["code_sha256"] != code
        or summary["outcome"] != "passed"
        or last_epoch != expected_epoch
        or summary["final_step"] != last_epoch * recipe.steps_per_epoch
        or summary["epochs"][-1]["epoch"] != last_epoch
        or summary["replayed_epochs"].get(str(last_epoch))
        != summary["epochs"][-1]["validation"]["logits_sha256"]
    ):
        raise ValueError("extension requires the verified endpoint of a matched primary run or extension")
    link = {
        "directory": str(parent.resolve()),
        "run_sha256": run_sha,
        "summary_sha256": summary_sha,
        "state_sha256": summary["state_sha256"],
    }

    def candidate(record):
        return {
            "directory": link["directory"],
            "run_sha256": run_sha,
            "epoch": record["epoch"],
            "model": record["model"],
            "selection_score": record["validation"]["metrics"]["selection_score"],
        }

    if mode == "train":
        primary_best = candidate(next(record for record in summary["epochs"] if record["epoch"] == summary["best"]))
        extended_best = primary_best
    else:
        primary_best = summary["primary_best"]
        extended_best = summary["extended_best"]
    return {
        **link,
        "mode": mode,
        "start_epoch": start_epoch,
        "last_epoch": last_epoch,
        "last_model": summary["epochs"][-1]["model"],
        "primary_best": primary_best,
        "extended_best": extended_best,
    }


def _empty_state():
    return {
        "losses": [], "gradient_norms": [], "epochs": [], "train_epochs": [],
        "train_seconds": 0.0, "train_memory": {}, "epoch_train_seconds": 0.0, "epoch_train_memory": {},
    }


def _train_step(head, optimizer, scheduler, train, batch, pos_weight, clip, device):
    indices = torch.tensor(batch, dtype=torch.long)
    rows = train.rows.index_select(0, indices).to(device)
    coverage = train.coverage.index_select(0, indices).to(device)
    optimizer.zero_grad(set_to_none=True)
    loss = mask_loss(head(rows, TRAIN_GRID), coverage, pos_weight)
    loss.backward()
    if any(param.grad is None for param in head.parameters()):
        raise ValueError("missing S0 gradient")
    gradient_norm = torch.nn.utils.clip_grad_norm_(
        head.parameters(), clip, error_if_nonfinite=True, foreach=False,
    )
    optimizer.step()
    scheduler.step()
    if any(not torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError("nonfinite S0 parameters after optimizer update")
    return float(loss.detach()), float(gradient_norm)


@torch.no_grad()
def _validation(head, design, pos_weight, batch_size, device, evaluate):
    head.eval()
    _reset_memory(device)
    started = time.perf_counter()
    logits = torch.empty_like(design.coverage)
    for start in range(0, len(design.ids), batch_size):
        stop = start + batch_size
        logits[start:stop].copy_(head(design.rows[start:stop].to(device), TRAIN_GRID))
    inference_seconds = time.perf_counter() - started
    peaks = _memory(device)
    metrics_started = time.perf_counter()
    loss = float(mask_loss(logits, design.coverage, pos_weight))
    metrics = evaluate(logits, design.rows, design.coverage, design.categories, design.visibility)
    score = metrics.get("selection_score")
    if type(score) not in (int, float) or not 0 <= score <= 1:
        raise ValueError("design metrics lack a finite two-budget macro defect recall score")
    scores = logits.numpy().astype("<f4", copy=False).tobytes()
    return {
        "loss": loss,
        "logits_sha256": sha_bytes(scores),
        "metrics": metrics,
        "inference_seconds": inference_seconds,
        "metrics_seconds": time.perf_counter() - metrics_started,
        "inference_images_per_second": len(design.ids) / inference_seconds,
        **peaks,
    }, scores


def _verify_epochs(root, run_sha, run, records, selected, design, pos_weight, recipe, device, evaluate):
    replays = {}
    for record in records:
        if record["epoch"] not in selected.values():
            continue
        restored = _restore_epoch(root, run_sha, record, run["head"], device)
        check, scores = _validation(restored, design, pos_weight, recipe.batch_size, device, evaluate)
        original = record["validation"]
        if any(check[key] != original[key] for key in ("loss", "logits_sha256", "metrics")):
            raise ValueError(f"restored epoch {record['epoch']} disagrees with the original design readout")
        if read_locked(root / original["logits_file"], original["logits_sha256"]) != scores:
            raise ValueError(f"restored epoch {record['epoch']} disagrees with the recorded logits")
        replays[str(record["epoch"])] = check["logits_sha256"]
        _event(
            root, "validation_replay", epoch=record["epoch"], model=record["model"],
            logits_sha256=check["logits_sha256"], inference_seconds=check["inference_seconds"],
            metrics_seconds=check["metrics_seconds"],
        )
    return replays


def _selected_epochs(root, run_sha, run, records, design, pos_weight, recipe, device, evaluate):
    last = records[-1]
    parent = run["parent"]
    if parent is None:
        best = max(records, key=lambda row: (row["validation"]["metrics"]["selection_score"], -row["epoch"]))
        selected = {"reference": recipe.reference_epoch, "best": best["epoch"], "last": last["epoch"]}
        epochs = selected
    else:
        epochs = {"last": last["epoch"]}
        candidate = {
            "directory": str(root.resolve()),
            "run_sha256": run_sha,
            "epoch": last["epoch"],
            "model": last["model"],
            "selection_score": last["validation"]["metrics"]["selection_score"],
        }
        incumbent = parent["extended_best"]
        selected = {
            **epochs,
            "primary_best": parent["primary_best"],
            "extended_best": candidate if candidate["selection_score"] > incumbent["selection_score"] else incumbent,
        }
    replays = _verify_epochs(
        root, run_sha, run, records, epochs, design, pos_weight, recipe, device, evaluate,
    )
    return {**selected, "replayed_epochs": replays}


def run_training(
    root: Path, train: Split, design: Split | None, *, kind: str, smoke: bool, device: torch.device,
    evaluate=None, baselines=None, recipe=Recipe4096(), resume=False, stop_at=None, invocation=None,
    adjustment_reason=None, extend_from=None, parent_summary_sha256=None,
):
    """Run one arm with deterministic update checkpoints and epoch-level model selection."""
    expected = recipe.smoke_views if smoke else recipe.train_views
    if (
        len(train.ids) != expected
        or expected % recipe.batch_size
        or not 2 <= recipe.warmup_steps < recipe.updates
        or not (1 <= recipe.smoke_steps <= min(100, recipe.updates))
        or not 1 <= recipe.reference_epoch <= recipe.epochs
        or (design is None) != smoke
        or (design is not None and (len(design.ids) != recipe.design_views or not evaluate or not baselines))
        or (extend_from is None) != (parent_summary_sha256 is None)
        or (extend_from is not None and (smoke or root.resolve() == extend_from.resolve()))
    ):
        raise ValueError("cache cohort or optimization recipe does not match this run mode")
    if design is not None:
        validate_design(train, design, recipe.category_count)
    census = train.census()
    positive, negative = census["positive_cells"], census["negative_cells"]
    if not positive or not negative:
        raise ValueError("the training cohort needs both positive and negative cells before any update")
    pos_weight = min(recipe.positive_cap, negative / positive)

    runtime = _configure(device)
    code = code_fingerprint()
    parent = None
    if extend_from is not None:
        parent = _continuation_parent(
            extend_from, parent_summary_sha256, recipe, train, design, kind, runtime, code,
        )
    mode = "extension" if parent is not None else ("smoke" if smoke else "train")
    start_epoch = parent["last_epoch"] if parent is not None else 0
    start_step = start_epoch * recipe.steps_per_epoch
    batches = recipe.batches(train.ids, smoke=smoke, start_epoch=start_epoch)
    total = len(batches)
    final_step = start_step + total
    target = final_step if stop_at is None else stop_at
    if type(target) is not int or not start_step < target <= final_step:
        raise ValueError("--stop-at must be a global update within the frozen schedule")
    schedule = canonical([[train.ids[index] for index in batch] for batch in batches])
    head = _new_head(kind, recipe.seed).to(device)
    parameter_count = sum(p.numel() for p in head.parameters() if p.requires_grad)
    run = {
        "schema": SCHEMA,
        "mode": mode,
        "head": kind,
        "parameters": parameter_count,
        "linear_macs_per_view": TRAIN_GRID.n * sum(
            layer.in_features * layer.out_features for layer in (head.mlp[0], head.mlp[2])
        ),
        "runtime": runtime,
        "optimization": "AdamW FP32, no autocast, foreach=false, fused=false, hard BCE per image",
        "recipe": recipe.resolved(),
        "adjustment_reason": adjustment_reason,
        "updates": total,
        "start_epoch": start_epoch,
        "start_step": start_step,
        "final_step": final_step,
        "parent": parent,
        "model_revision": MODEL_REVISION,
        "dataset_revision": DATASET_REVISION,
        "grid": [TRAIN_GRID.h, TRAIN_GRID.w],
        "train": train.provenance,
        "design": design.provenance if design is not None else None,
        "training_census": census,
        "positive_weight": pos_weight,
        "schedule_sha256": sha_bytes(schedule),
        "code_sha256": code,
    }

    with locked_run(root, run, resume=resume) as run_sha:
        _publish(root / "schedule.json", schedule)
        _event(root, "invocation", host=socket.gethostname(), resume=resume, stop_at=target, **(invocation or {}))
        baseline_sha = None
        if design is not None:
            _publish(root / "design-order.json", canonical(list(design.ids)))
            baseline_path = root / "baselines.json"
            if baseline_path.exists():
                baseline_record = read_json(baseline_path)
                if (
                    baseline_record["run_sha256"] != run_sha
                    or baseline_record["design_sha256"] != design.provenance["sha256"]
                ):
                    raise ValueError("baseline record does not match the design cache")
                baseline_sha = sha_bytes(baseline_path.read_bytes())
            else:
                start = time.perf_counter()
                baseline_metrics = baselines(design.rows, design.coverage, design.categories, design.visibility)
                baseline_sha = _publish(
                    baseline_path,
                    canonical({
                        "run_sha256": run_sha, "design_sha256": design.provenance["sha256"],
                        "metrics": baseline_metrics, "seconds": time.perf_counter() - start,
                    }),
                )

        optimizer, scheduler = _optimizer(head, recipe)
        state = _empty_state()
        checkpoint_sha = None
        if resume and (root / "latest.json").exists():
            state, checkpoint_sha = _restore_training(
                root, run_sha, head, optimizer, scheduler, recipe, target,
                mode=mode, start_epoch=start_epoch, device=device,
            )
        elif parent is not None:
            preceding, digest = _restore_training(
                extend_from, parent["run_sha256"], head, optimizer, scheduler, recipe, start_step,
                mode=parent["mode"], start_epoch=parent["start_epoch"], device=device,
            )
            if len(preceding["losses"]) != start_step or digest != parent["state_sha256"]:
                raise ValueError("the source endpoint optimizer state differs from the pinned summary")
            state["losses"] = preceding["losses"]
            state["gradient_norms"] = preceding["gradient_norms"]
        else:
            torch.random.default_generator.manual_seed(recipe.seed)
            if device.type == "cuda":
                torch.cuda.manual_seed(recipe.seed)
        done = len(state["losses"])
        _reset_memory(device)
        head.train()
        for step in range(done + 1, target + 1):
            learning_rate = recipe.learning_rate(min(step, recipe.updates))
            started = time.perf_counter()
            try:
                loss, gradient_norm = _train_step(
                    head, optimizer, scheduler, train, batches[step - start_step - 1], pos_weight,
                    recipe.max_grad_norm, device,
                )
            except (RuntimeError, ValueError) as error:
                _event(root, "update_failed", step=step, error=str(error))
                raise
            elapsed = time.perf_counter() - started
            state["losses"].append(loss)
            state["gradient_norms"].append(gradient_norm)
            state["train_seconds"] += elapsed
            state["epoch_train_seconds"] += elapsed
            boundary = design is not None and step % recipe.steps_per_epoch == 0
            validate = boundary and (parent is None or step == final_step)
            save = boundary or step % recipe.checkpoint_interval == 0 or step == target
            if not save:
                continue
            memory = _memory(device)
            state["train_memory"] = _max_memory(state["train_memory"], memory)
            state["epoch_train_memory"] = _max_memory(state["epoch_train_memory"], memory)
            if boundary:
                epoch_start = step - recipe.steps_per_epoch
                epoch = step // recipe.steps_per_epoch
                record = {
                    "epoch": epoch, "step": step,
                    "train_loss": math.fsum(state["losses"][epoch_start:step]) / recipe.steps_per_epoch,
                    "train_seconds": state["epoch_train_seconds"],
                    "train_images_per_second": len(train.ids) / state["epoch_train_seconds"],
                    "train_memory": state["epoch_train_memory"],
                    "learning_rate": learning_rate,
                }
                state["train_epochs"].append(record)
                state["epoch_train_seconds"] = 0.0
                state["epoch_train_memory"] = {}
            if validate:
                validation, scores = _validation(head, design, pos_weight, recipe.batch_size, device, evaluate)
                logits_name = f"logits-epoch-{epoch:02d}-{validation['logits_sha256']}.f32le"
                _publish(root / logits_name, scores)
                validation["logits_file"] = logits_name
                state["epochs"].append({
                    **record, "validation": validation, "model": _model(root, run_sha, step, epoch, head),
                })
                head.train()
            if boundary:
                _reset_memory(device)
            state.update(
                head=head.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), rng=_rng_state(device),
            )
            write_state(root, run_sha, state)
            checkpoint_sha = read_json(root / "latest.json")["state_sha256"]
            summary = state["epochs"][-1] if validate else (record if boundary else None)
            _event(
                root, "epoch" if boundary else "checkpoint", step=step, state_sha256=checkpoint_sha,
                loss=loss, learning_rate=learning_rate, **({"epoch_summary": summary} if summary else {}),
            )

        if target != final_step:
            return {"outcome": "paused", "run_sha256": run_sha, "step": target, "state_sha256": checkpoint_sha}
        summary_path = root / "summary.json"
        if summary_path.exists():
            output = read_json(summary_path)
            if output["run_sha256"] != run_sha or output["state_sha256"] != checkpoint_sha:
                raise ValueError("completed summary does not match this run checkpoint")
            return output | {"summary_sha256": sha_bytes(summary_path.read_bytes())}
        selected = {}
        if design is not None:
            selected = _selected_epochs(
                root, run_sha, run, state["epochs"], design, pos_weight, recipe, device, evaluate,
            )
        output = {
            "outcome": "passed", "run_sha256": run_sha, "state_sha256": checkpoint_sha,
            "schedule_sha256": run["schedule_sha256"], "updates": total,
            "start_step": start_step, "final_step": final_step,
            "epochs": state["epochs"], "train_epochs": state["train_epochs"], "baselines_sha256": baseline_sha,
            "train_seconds": state["train_seconds"],
            "train_images_per_second": (total * recipe.batch_size) / state["train_seconds"],
            "images_processed": total * recipe.batch_size,
            "train_memory": state["train_memory"], "log": "events.jsonl",
            "last_loss": state["losses"][-1], "first_loss": state["losses"][start_step],
            "max_preclip_gradient_norm": max(state["gradient_norms"][start_step:]),
            **selected,
        }
        output_sha = _publish(summary_path, canonical(output))
        _event(root, "completed", step=final_step, summary_sha256=output_sha)
        return output | {"summary_sha256": output_sha}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--train-sha256", required=True)
    parser.add_argument("--design-sha256")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--kind", required=True, choices=HEADS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--batch-size", type=int, choices=(16, 32), default=16)
    parser.add_argument("--peak-lr", type=float, default=5e-4)
    parser.add_argument("--expanded", action="store_true", help="use the separately frozen 8,192-view cache")
    parser.add_argument("--adjustment-reason", help="evidence supporting a separate adjustment run")
    parser.add_argument("--extend-from", type=Path, help="completed primary or 10-epoch extension directory")
    parser.add_argument("--parent-summary-sha256", help="independently pinned predecessor summary SHA-256")
    args = parser.parse_args(argv)
    if args.smoke == bool(args.design_sha256):
        parser.error("supply --design-sha256 for formal training only")
    if not is_digest(args.train_sha256) or (args.design_sha256 and not is_digest(args.design_sha256)):
        parser.error("cache index SHA-256 digests must be pinned")
    if not 1e-4 <= args.peak_lr <= 5e-4:
        parser.error("--peak-lr must be between 1e-4 and 5e-4")
    adjusted = args.expanded or args.batch_size != 16 or args.peak_lr != 5e-4
    if adjusted and (args.smoke or not (args.adjustment_reason or "").strip()):
        parser.error("adjustments require a separate formal run and --adjustment-reason")
    if (args.extend_from is None) != (args.parent_summary_sha256 is None):
        parser.error("extension requires --extend-from and --parent-summary-sha256 together")
    if args.extend_from is not None and (args.smoke or adjusted or not is_digest(args.parent_summary_sha256)):
        parser.error("extend a primary recipe through a pinned completed predecessor")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        parser.error("expose exactly one authorized GPU with CUDA_VISIBLE_DEVICES")
    from .materialized import load_split
    from .metrics4096 import baselines, evaluate

    recipe = replace(
        Recipe4096(), train_views=8192 if args.expanded else 4096, batch_size=args.batch_size,
        max_lr=args.peak_lr,
    )
    started = time.perf_counter()
    role = "smoke" if args.smoke else "train"
    count = recipe.smoke_views if args.smoke else recipe.train_views
    train = Split.from_cache(load_split(args.cache, role, args.train_sha256), count)
    train_seconds = time.perf_counter() - started
    design = None
    if args.design_sha256:
        started = time.perf_counter()
        design = Split.from_cache(load_split(args.cache, "design", args.design_sha256), recipe.design_views)
    output = run_training(
        args.out, train, design, kind=args.kind, smoke=args.smoke, device=torch.device("cuda:0"),
        evaluate=evaluate, baselines=baselines, resume=args.resume, stop_at=args.stop_at,
        adjustment_reason=args.adjustment_reason,
        extend_from=args.extend_from, parent_summary_sha256=args.parent_summary_sha256,
        invocation={
            "command": [sys.executable, "-B", "-m", "s0.fit4096", *(sys.argv[1:] if argv is None else argv)],
            "cwd": str(Path.cwd()),
            "cache_load_seconds": {
                role: train_seconds, "design": time.perf_counter() - started if design is not None else None,
            },
        },
    )
    print(canonical(output).decode(), end="")


if __name__ == "__main__":
    main()
