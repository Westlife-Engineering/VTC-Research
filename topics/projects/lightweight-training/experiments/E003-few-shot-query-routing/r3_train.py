"""Train R3 reference-weighting or R4 additive heads on the same visible training masks."""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from math import isfinite
from pathlib import Path
from time import perf_counter

import torch

import engine
import panels
import routing
import routing_extra as extra


_MODES = ("r2", "r2_center", "wide")
_SEED = 42
_ROWS = 3072
_VISIBLE = 1536
_BATCH = 8
_LR = 0.001


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _memory(device):
    if device.type != "cuda":
        return None
    return dict(
        allocated=torch.cuda.memory_allocated(device),
        reserved=torch.cuda.memory_reserved(device),
        peak_allocated=torch.cuda.max_memory_allocated(device),
        peak_reserved=torch.cuda.max_memory_reserved(device),
    )


@contextmanager
def _timed(device, times, name):
    start = perf_counter()
    yield
    _sync(device)
    times[name] += perf_counter() - start


def _ordered_masks(rows, path):
    engine.check(len(rows) == _ROWS and all(row["role"] == "train" for row in rows),
                 "R3 requires the full locked training panel")
    engine.check(len({row["view_id"] for row in rows}) == len(rows)
                 and len({row["group_id"] for row in rows}) == len(rows),
                 "R3 training panel duplicates an inspection image or workpiece")
    masks = list(engine.lines(path))
    by_view = {mask["view_id"]: mask for mask in masks}
    visible = [row for row in rows if row["visibility"] == "visible"]
    engine.check(len(masks) == len(by_view) == len(visible) == _VISIBLE
                 and set(by_view) == {row["view_id"] for row in visible},
                 "R3 visible training rows and mask manifest differ")
    for row in visible:
        mask = by_view[row["view_id"]]
        keys = ("group_id", "view_id", "role", "visibility", "mask_sha256", "mask_pixels")
        engine.check(all(row[key] == mask[key] for key in keys)
                     and mask["mask_uri"].endswith("#" + mask["mask_sha256"]),
                     "R3 training mask identity differs from the panel")
    return [(row, by_view[row["view_id"]]) for row in visible]


def _checkpoint(head, optimizer, directory, mode, step):
    path = directory / f"step-{step:04d}.pt"
    pending = path.with_suffix(".tmp")
    with pending.open("xb") as stream:
        kind = dict(family="r4") if isinstance(head, extra.R4Head) else {}
        torch.save(dict(mode=mode, step=step, seed=_SEED, model=head.state_dict(), **kind,
                        optimizer=optimizer.state_dict()), stream)
    saved = torch.load(pending, map_location="cpu", weights_only=True)
    engine.check(all(torch.equal(value.cpu(), saved["model"][key])
                     for key, value in head.state_dict().items()), "R3 checkpoint state differs")
    pending.rename(path)
    return dict(mode=mode, step=step, seed=_SEED, path=str(path), sha256=panels.digest(path),
                weights=engine.weights(head), **kind)


def load_head(record, device):
    """Reopen a verified R3 checkpoint as a frozen evaluation module."""
    path = Path(record["path"])
    engine.check(panels.digest(path) == record["sha256"], "R3 checkpoint digest differs")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    engine.check(all(saved[key] == record[key] for key in ("mode", "step", "seed"))
                 and saved["mode"] in _MODES and saved["seed"] == _SEED,
                 "R3 checkpoint identity differs")
    family = record.get("family", "r3")
    engine.check(saved.get("family", "r3") == family and family in ("r3","r4") and
                 (family=="r3" or saved['mode']!="r2_center"), "wrong router family")
    with torch.random.fork_rng(devices=[]):
        head = extra.R3Head() if family=="r3" else extra.R4Head()
    head.load_state_dict(saved["model"], strict=True)
    engine.check(engine.weights(head) == record["weights"], "R3 loaded head digest differs")
    return head.to(device).eval().requires_grad_(False)


def _inputs(host, row, bank, cached_periphery, device, stage):
    _, refs, ids = bank.get(row, "AB")
    expected = [ref[1] for ref in row["refs"][:2]]
    engine.check(ids == expected and len(set(ids)) == len(refs) == 2,
                 "R3 requires the row's two distinct locked supports")
    with _timed(device, stage, "feature_read"):
        features = engine.query(host, row, must_hit=True)
    with _timed(device, stage, "prepare"):
        query = routing.prepare(features["h16"])
        for ref, vid in zip(refs, ids, strict=True):
            if vid not in cached_periphery:
                cached_periphery[vid] = extra.prepare_periphery(ref)
        peripheries = [cached_periphery[vid] for vid in ids]
    with _timed(device, stage, "match_r2"):
        r2 = extra.r3_inputs(query, refs, ref_peripheries=peripheries)
        ablated = r2.without_geometry()
    with _timed(device, stage, "match_wide"):
        wide = extra.r3_inputs(query, refs, "wide")
    return (r2, ablated, wide), ids


@torch.no_grad()
def _initial_control(head, evidence):
    if isinstance(head,extra.R4Head):
        error = (head(evidence)-evidence.distances.mean(0)).abs().max().item()
        engine.check(error==0, "R4 zero layer failed mean replay")
        return dict(mean_start=True,max_score_error=error)
    scores, weights = head(evidence, return_weights=True)
    error_weight = (weights - 0.5).abs().max().item()
    error_score = (scores - evidence.distances.mean(dim=0)).abs().max().item()
    engine.check(error_weight == error_score == 0, "R3 zero layer failed uniform-weight replay")
    return dict(reference_weight=0.5, max_weight_error=error_weight, max_score_error=error_score)


def _step(batch, heads, optimizers, device, number):
    started = perf_counter()
    measurements = {}
    for mode in heads:
        i = _MODES.index(mode)
        head = heads[mode]
        optimizer = optimizers[mode]
        costs = Counter()
        with _timed(device, costs, "forward_loss"):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.stack([extra.pair_loss(head(evidence[i]), mask)
                                for evidence, mask in batch]).mean()
        with _timed(device, costs, "backward"):
            loss.backward()
            gradient = torch.cat([p.grad.detach().flatten() for p in head.parameters()]).norm().item()
            loss_value = loss.detach().item()
            engine.check(isfinite(loss_value) and isfinite(gradient), "R3 nonfinite loss or gradient")
        with _timed(device, costs, "optimizer"):
            optimizer.step()
        measurements[mode] = dict(loss=loss_value, grad_norm=gradient, seconds=dict(costs))
    return dict(step=number, images=len(batch), modes=measurements, seconds=perf_counter() - started,
                memory_bytes=_memory(device))


@torch.inference_mode(False)
@torch.enable_grad()
def train(host, rows, bank, out, *, family="r3"):
    """Fit each head once and save matched-data training evidence."""
    engine.check(family in ("r3","r4"), "unknown mask-supervised experiment")
    modes = _MODES if family=="r3" else ("r2","wide")
    out = Path(out).resolve()
    engine.check(out.is_dir() and not any(out.iterdir()), "R3 output must be an existing empty directory")
    started = perf_counter()
    device = torch.device(host.device)
    cpu = torch.device("cpu")
    frozen = tuple(host.model.parameters())
    versions = tuple(p._version for p in frozen)
    engine.check(all(not p.requires_grad and p.grad is None for p in frozen), "R3 backbone must be frozen")
    hits_before, writes_before = host.hits, host.writes
    mask_path = engine.MAN / (engine.TRAIN + "-masks.jsonl")
    mask_digest = panels.digest(mask_path)
    ordered = _ordered_masks(rows, mask_path)
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    memory_before = _memory(device)

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(_SEED)
        template = extra.R3Head() if family=="r3" else extra.R4Head()
    heads = {mode: deepcopy(template).to(device).train() for mode in modes}
    optimizers = {mode: torch.optim.AdamW(head.parameters(), lr=_LR, weight_decay=0)
                  for mode, head in heads.items()}
    stage = Counter()
    checkpoints = {mode: [] for mode in modes}
    first_control, cached_periphery = {}, {}
    statistics = {mode: Counter() for mode in modes}

    def save(step):
        with _timed(device, stage, "checkpoint"):
            for mode in modes:
                checkpoints[mode].append(_checkpoint(heads[mode], optimizers[mode],
                                                     out / mode, mode, step))

    def optimize(batch, file, number):
        with _timed(device, stage, "fit"):
            result = _step(batch, heads, optimizers, device, number)
        for mode, item in result["modes"].items():
            info = statistics[mode]
            info["loss_sum"] += item["loss"] * len(batch)
            info["nonzero_gradient_steps"] += int(item["grad_norm"] > 0)
            for phase, duration in item["seconds"].items():
                info[phase + "_s"] += duration
        engine.log(file, **result)
        file.flush()
        if number % 96 == 0:
            save(number)

    for mode in modes:
        (out / mode).mkdir()
    save(0)
    engine.check(len({items[0]["weights"] for items in checkpoints.values()}) == 1,
                 "R3 heads do not share identical initialization")

    skipped, eligible, total_positive, total_negative, total_pairs = 0, 0, 0, 0, 0
    batch, steps = [], 0
    population = 16**2
    with (out / "inputs.jsonl").open("x") as inputs, (out / "steps.jsonl").open("x") as step_file:
        for row, record in ordered:
            with _timed(cpu, stage, "mask"):
                grid = torch.as_tensor(panels.training_mask_grid(record))
                engine.check(grid.dtype == torch.bool and grid.shape == (16, 16), "R3 training mask shape")
                grid = grid.flatten()
                positive = int(grid.sum())
                negative = population - positive
                is_eligible = 0 < positive < population
            row_evidence = dict(
                group_id=row["group_id"], view_id=row["view_id"], image_sha256=row["image_sha256"],
                mask_sha256=record["mask_sha256"], mask_grid_sha256=engine.tensor_hash(grid),
                mask_pixels=record["mask_pixels"], positive_cells=positive, negative_cells=negative,
                cell_pairs=positive * negative, eligible=is_eligible,
            )
            if not is_eligible:
                skipped += 1
                engine.log(inputs, **row_evidence, reason="missing_positive_or_negative_cells")
                continue

            evidence, ids = _inputs(host, row, bank, cached_periphery, device, stage)
            with _timed(device, stage, "mask_transfer"):
                target = grid.to(device)
            if not first_control:
                first_control = {mode: _initial_control(heads[mode], evidence[_MODES.index(mode)])
                                 for mode in modes}
            eligible += 1
            total_positive += positive
            total_negative += negative
            total_pairs += positive * negative
            engine.log(inputs, **row_evidence, router_support_ids=ids,
                       step=(eligible + _BATCH - 1) // _BATCH)
            batch.append((evidence, target))
            if len(batch) == _BATCH:
                steps += 1
                optimize(batch, step_file, steps)
                inputs.flush()
                batch.clear()
        tail = len(batch)
        if tail:
            steps += 1
            optimize(batch, step_file, steps)

    engine.check(eligible > 0 and eligible + skipped == len(ordered), "R3 mask exposure is incomplete")
    engine.check(host.hits - hits_before == eligible and host.writes == writes_before,
                 "R3 inspected features must come from the frozen cache")
    engine.check(tuple(p._version for p in frozen) == versions
                 and all(not p.requires_grad and p.grad is None for p in frozen),
                 "R3 training changed the frozen backbone")
    engine.check(panels.digest(mask_path) == mask_digest, "R3 training mask manifest changed")
    if checkpoints[modes[0]][-1]["step"] != steps:
        save(steps)

    results = {}
    for mode, head in heads.items():
        records = checkpoints[mode]
        stats = statistics[mode]
        engine.check(stats["nonzero_gradient_steps"] > 0
                     and records[0]["weights"] != records[-1]["weights"]
                     and all(p.isfinite().all().item() for p in head.parameters()),
                     f"R3 {mode} did not yield a finite nonzero head update")
        optimizers[mode].zero_grad(set_to_none=True)
        head.eval().requires_grad_(False)
        results[mode] = dict(
            parameters=sum(p.numel() for p in head.parameters()), initial_control=first_control[mode],
            checkpoints=records, final=records[-1], mean_loss=stats["loss_sum"] / eligible,
            nonzero_gradient_steps=int(stats["nonzero_gradient_steps"]),
            stage_seconds={phase: seconds for phase, seconds in stats.items() if phase.endswith("_s")},
            frozen=True,
        )
    result = dict(
        seed=_SEED, role="train", panel=engine.TRAIN, panel_rows=len(rows),
        mask_manifest=dict(path=str(mask_path), sha256=mask_digest), masks_read=len(ordered),
        eligible_images=eligible, skipped_images=skipped, steps=steps, full_batch=_BATCH,
        tail_images=tail, positive_cells=total_positive, negative_cells=total_negative,
        positive_negative_pairs=total_pairs, optimizer="AdamW", lr=_LR, weight_decay=0,
        memory_bytes=dict(start=memory_before, end=_memory(device),
                          periphery_cache=sum(v.cache_bytes() for v in cached_periphery.values())),
        periphery_views=len(cached_periphery), cached_query_hits=eligible,
        mask_stream_sha256=panels.digest(out / "inputs.jsonl"),
        steps_sha256=panels.digest(out / "steps.jsonl"),
        stage_seconds=dict(stage), wall_s=perf_counter() - started, heads=results,
    )
    if family=="r4":
        result["family"] = family
    panels.save_json(out / (family+".json"), result)
    return result
