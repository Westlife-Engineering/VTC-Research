"""Trusted post-score E001/E002 comparison for E002 PLAN §4."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import rankdata

from .provenance import ARMS, BASE, HERE, PLAN_SHA, ROOT, checked, digest, read, sha, write
from .windows import cpu_select, side

IMAGE_KEY = ["uid", "arm", "method", "ref"]
MODEL_KEY = ["uid", "arm", "model_scale", "model_role"]
PRIMARY_MODEL = ("M", "ref")
TIER_PAIRS = tuple(zip(ARMS, ARMS[1:]))
JOINT = {0: "neither", 1: "signal_only", 2: "model_only", 3: "both"}
TRANSITION = {0: "both_missed", 1: "reverse_miss", 2: "new_detection", 3: "both_detected"}
CROSS_GROUP = ["db", "category", "arm", "method", "ref", "model_scale", "model_role", "kind"]
MODEL_FIELDS = [
    *MODEL_KEY, "model_ref_uid", "model_score", "model_peak_score", "model_threshold",
    "model_margin", "model_opened", "model_seconds", "model_status", "heatmap",
    "model_peak_x", "model_peak_y", "model_peak_component", "flat_peak",
    "model_coverage", "model_miss", "model_x1", "model_y1", "model_x2", "model_y2", "model_side",
    "grid_h", "grid_w", "valid_grids", "width", "height", "effective_width", "effective_height",
    "canvas_width", "canvas_height", "pad_right", "pad_bottom", "scale_x", "scale_y",
    "source_file", "source_sha256", "attempt", "from_stage", "replay_file", "replay_sha256",
]
REGION_MODEL_FIELDS = [
    *MODEL_KEY, "component", "pixels", "model_covered", "model_peak_here",
    "source_contrast", "tier_contrast", "contrast_delta", "mask_vanished", "tier_mask_pixels",
    "short_side", "touches_edge",
]


def need(condition, message):
    if not condition:
        raise ValueError(message)


def existing_file(base, name):
    base = base.resolve()
    path = (base / name).resolve()
    need(path.is_relative_to(base) and path != base, f"path escapes its evidence directory: {name}")
    return path


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def verify_files(folder, hashes, *, allow_unavailable_grids=False):
    """Check receipted files. Return IDs of grid artifacts to isolate at the row level."""
    files = set(hashes)
    listed = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    need(not listed - files, f"unreceipted files in {folder}")
    unavailable = {}
    for name, expected in hashes.items():
        path = existing_file(folder, name)
        try:
            if not path.is_file():
                raise FileNotFoundError(path)
            checked(path, expected)
        except (FileNotFoundError, ValueError) as error:
            if not (allow_unavailable_grids and path.suffix == ".npz"):
                raise
            unavailable[path] = "missing_heatmap" if isinstance(error, FileNotFoundError) else "grid_hash_conflict"
    return unavailable


def e002_gate(stage, folder):
    # No parent outcome is opened before the E002 comparison has been sealed.
    score = read(folder / "score.json")
    current = read(ROOT / "meta/inputs.json")
    need(score["stage"] == stage and score["inputs"] == digest(current), "score receipt does not match stage/input lock")
    for name in ("images.pkl", "regions.pkl"):
        checked(existing_file(folder, name), score["files"][name])
    if stage == "P3":
        freeze = read(ROOT / "stages/P2b/freeze.json")
        checked(ROOT / "stages/P2b/candidate-lock.json", freeze["lock_sha"])
        checked(ROOT / "stages/P2b/accepted.json", freeze["p2b"])
        need(freeze["confirmation_ids"] == digest(current["stages"]["P3"]), "confirmation roster freeze differs")
        need(freeze["protocol"] == score["protocol"], "confirmation protocol freeze differs")
    return score, current


def parent_context(stage, e002_inputs=None):
    from . import prepare
    from fad import data, geometry, metrics

    need((ROOT / "meta/anonymous.key").is_file(), "missing frozen E002 anonymous key")
    ids, inputs = prepare.manifest()
    if e002_inputs is not None:
        need(digest(inputs) == digest(e002_inputs), "E002 frozen inputs differ")
    parent = prepare.PARENT.resolve()
    path = parent / "run.json"
    run = read(path)
    source = parent / "source"
    sources = {p.relative_to(source).as_posix(): sha(p) for p in source.rglob("*") if p.is_file()}
    matrix = read(parent / "matrix.json")
    need(digest(matrix) == run["config_hash"] == inputs["parent_cfg"], "E001 matrix drift")
    need(digest(sources) == run["working_tree_hash"], "E001 code snapshot drift")
    need(run["evaluator_revision"] == sources["fad/evaluate.py"], "E001 evaluator drift")
    need(run["run_id"] == parent.name and Path(run["snapshot_uri"]).resolve() == source, "E001 run identity drift")
    for module in (data, geometry, metrics):
        name = module.__name__.split(".")[-1]
        need(Path(module.__file__).resolve() == source / "fad" / f"{name}.py", f"foreign import {module.__name__}")
    checked(parent / "pip.freeze", run["environment"])
    need(sha(HERE / "PLAN.md") == PLAN_SHA, "E002 plan drift")
    pixel_pool = "confirm" if stage == "P3" else "dev"
    meta = ROOT / "meta"
    pixels = read(meta / f"{pixel_pool}-pixels.json")
    verified = read(meta / f"{pixel_pool}-verified.json")
    need(
        verified["config"] == digest(inputs) and verified["decoded"] == digest(pixels),
        "E002 per-image pixel verification drift",
    )
    versions = dict(
        parent_run=run["run_id"],
        parent_uri=str(parent),
        run_sha256=sha(path),
        matrix_sha256=sha(parent / "matrix.json"),
        protocol_sha256=run["config_hash"],
        source_sha256=run["working_tree_hash"],
        git_commit=run["git_commit"],
        evaluator_sha256=run["evaluator_revision"],
        dataset_revision=run["dataset_revision"],
        manifest=prepare.MANIFEST,
        e002_run=ROOT.name,
        e002_input_digest=digest(inputs),
        e002_pixels_digest=digest(pixels),
        e002_anonymous_key_sha256=inputs["key_sha256"],
        plan_sha256=PLAN_SHA,
        cross_sha256=sha(HERE / "signalops/cross.py"),
        windows_sha256=sha(HERE / "signalops/windows.py"),
    )
    return parent, matrix, ids, inputs["stages"][stage], pixels, versions


def accepted_parent(parent, stage, versions):
    """Resolve the only eligible attempt through the accepted E001 stage receipt."""
    folder = parent / stage
    acceptance = folder / "accepted.json"
    if not acceptance.is_file():
        return None
    receipt = read(acceptance)
    need(receipt["status"] == "passed" and receipt["stage"] == stage, f"E001 {stage} has no passed acceptance")
    need(receipt["protocol_sha"] == versions["protocol_sha256"], f"E001 {stage} protocol mismatch")
    need(receipt["source_sha"] == versions["source_sha256"], f"E001 {stage} source mismatch")
    scores = existing_file(folder, receipt["scores"])
    verify_files(scores, receipt["files"])
    for name, expected in receipt["ledgers"].items():
        checked(existing_file(folder, name) / "passed.json", expected)
    quality = folder / "quality-vision"
    ledger = read(checked(quality / "passed.json", receipt["ledgers"]["quality-vision"]))
    attempt = existing_file(quality, ledger["attempt"])
    unavailable = verify_files(attempt, ledger["files"], allow_unavailable_grids=True)
    trace = dict(
        stage=stage, acceptance=str(acceptance), acceptance_sha256=sha(acceptance),
        scores=str(scores), scores_sha256=digest(receipt["files"]),
        attempt=ledger["attempt"], ledger_sha256=receipt["ledgers"]["quality-vision"],
        ledger_files_sha256=digest(ledger["files"]),
    )
    return scores, attempt, unavailable, trace


def kind_for(row):
    if row["label"] == 0:
        return "normal"
    return "tiny" if row["tiny"] else "other"


def bind_identity(uid, row, pixel, shapes, arms):
    need(pixel["uid"] == uid and pixel["rgb"] == row["rgb_sha256"], f"RGB identity mismatch: {uid}")
    for arm in arms:
        info = pixel["shapes"][arm]
        expected = shapes[f'{row["width"]}x{row["height"]}'][arm]
        need(
            (info["width"], info["height"]) == (expected["effective_width"], expected["effective_height"]),
            f"tier geometry mismatch: {uid} {arm}",
        )
    need(pixel["shapes"]["N"]["rgb"] == row["rgb_sha256"], f"native RGB mismatch: {uid}")


def planned_cases(spec):
    return {
        arm: [case for case in spec["cases"] if case["arm"] == arm]
        for arm in ARMS
    }


def collect_rows(stage, matrix, accepted, manifest, audit):
    """Verify task inputs, partitions, prediction keys and recorded failures."""
    _, attempt, unavailable, trace = accepted
    spec_by_category = matrix["stages"][stage]
    results = defaultdict(dict)
    failures = defaultdict(dict)
    seen = defaultdict(set)
    quarantined = defaultdict(set)
    for task_path in sorted(attempt.glob("*/task.json")):
        task = read(task_path)
        need(task["kind"] == "quality" and task["mode"] == "vision", f"wrong E001 task type: {task_path}")
        for unit in task["work"]:
            category = unit["spec"]["category"]
            spec = spec_by_category[category]
            need(unit["spec"] == spec, f"E001 task has unlocked model inputs: {category}")
            folder = task_path.parent / category
            allowed = set(spec["queries"] + spec["cal"])
            assigned = unit["ids"]
            need(read(folder / "done.json")["ids"] == assigned, f"task completion differs: {folder}")
            need(set(unit["rows"]) == set(assigned) | set(spec["refs"].values()), f"wrong task support: {folder}")
            need(set(assigned) <= allowed and len(assigned) == len(set(assigned)), f"foreign/duplicate assigned IDs: {folder}")
            conflicted = set(assigned) & seen[category]
            for image_id in conflicted:
                audit.append(dict(stage=stage, category=category, id=image_id, issue="duplicate_e001_shard"))
            seen[category].update(assigned)
            bad_support = False
            for image_id, worker_row in unit["rows"].items():
                locked = manifest[image_id]
                mismatch = sorted(k for k, value in worker_row.items() if locked.get(k) != value)
                essential = {"id", "dataset", "width", "height", "file_sha256", "rgb_sha256"}
                if mismatch or not essential <= worker_row.keys():
                    audit.append(dict(stage=stage, category=category, id=image_id, issue="e001_identity_conflict", fields=mismatch))
                    if image_id in spec["refs"].values():
                        bad_support = True
                    else:
                        conflicted.add(image_id)
            if bad_support:
                conflicted.update(assigned)
            quarantined[category].update(conflicted)
            oom = list(jsonl(folder / "oom.jsonl")) if (folder / "oom.jsonl").exists() else []
            cases = planned_cases(spec)
            for item in jsonl(folder / "vision.jsonl"):
                image_id, arm = item["id"], item["arm"]
                need(image_id in assigned, f"query outside task partition: {folder}")
                if arm not in ARMS:
                    continue
                key = image_id, arm
                if key in results[category] or image_id in conflicted:
                    results[category].pop(key, None)
                    failures[category][key] = "identity_or_duplicate_conflict"
                    audit.append(dict(stage=stage, category=category, id=image_id, arm=arm, issue=failures[category][key]))
                    continue
                if key in failures[category]:
                    continue
                need(item["seconds"] >= 0 and math.isfinite(item["seconds"]), f"invalid prediction duration: {key}")
                path = existing_file(folder, item["file"])
                need(path.parent == folder.resolve(), f"nested score file: {path}")
                # The opened ledger already authenticated every available file in the attempt.
                valid_hash = path not in unavailable and path.is_file() and sha(path) == item["sha256"]
                heatmap = "available"
                if not valid_hash:
                    heatmap = unavailable.get(path, "grid_hash_conflict")
                    audit.append(dict(stage=stage, category=category, id=image_id, arm=arm, issue=heatmap))
                    if heatmap != "missing_heatmap":
                        failures[category][key] = heatmap
                        continue
                layer_names = spec["layers"] + (["32_pool"] if "merger" in spec["layers"] else [])
                want = {
                    f'{arm}.{case["reference"]}.{case["role"]}.{layer}'
                    for case in cases[arm] for layer in layer_names
                }
                actual = set(item["scores"])
                missing_n = {name for name in want if name.startswith("N.N.")}
                tolerated = arm == "N" and actual == want - missing_n and any(
                    rec["step"] == "reference" and rec["arm"] == "N" and rec["attempt"] == 2 for rec in oom
                )
                if actual != want and not tolerated:
                    audit.append(dict(stage=stage, category=category, id=image_id, arm=arm, issue="model_readout_mismatch"))
                    failures[category][key] = "model_readout_mismatch"
                    continue
                for score, peak in item["scores"].values():
                    need(0 <= score <= peak + 1e-6 and 0 <= peak <= 2, f"invalid cosine scores: {key}")
                results[category][key] = dict(
                    item, path=path, heatmap=heatmap, attempt=trace["attempt"],
                    from_stage=stage,
                )
            for image_id in assigned:
                for arm, planned in cases.items():
                    key = image_id, arm
                    if planned and key not in results[category] and key not in failures[category]:
                        known_oom = any(
                            rec["arm"] == arm and rec["attempt"] == 2
                            and (rec.get("id") == image_id or image_id in rec.get("skipped_ids", []))
                            for rec in oom
                        )
                        failures[category][key] = "query_oom" if known_oom else "prediction_missing"
    need(set(seen) == set(spec_by_category), "incomplete E001 task categories")
    for category, spec in spec_by_category.items():
        expected = set(spec["queries"] + spec["cal"])
        for image_id in expected - seen[category]:
            audit.append(dict(stage=stage, category=category, id=image_id, issue="e001_task_missing"))
    for category, foreign_ids in quarantined.items():
        for image_id in foreign_ids:
            for arm in ARMS:
                key = image_id, arm
                results[category].pop(key, None)
                failures[category][key] = "identity_or_duplicate_conflict"
    return results, failures


def replay_sources(prior, current, audit):
    """Copy P2a evidence only when the P2b replay matches it exactly."""
    replacements = {}
    for category, items in prior.items():
        for index, earlier in items.items():
            later = current[category].get(index)
            if later is None:
                continue
            for key, values in earlier["scores"].items():
                if not key.endswith(".16"):
                    continue
                same_scores = values == later["scores"].get(key)
                same_grids = earlier["heatmap"] == later["heatmap"] == "available"
                if same_grids and same_scores:
                    with np.load(earlier["path"], allow_pickle=False) as old, np.load(later["path"], allow_pickle=False) as new:
                        same_grids = np.array_equal(old[key], new[key])
                if not (same_scores and same_grids):
                    audit.append(dict(category=category, id=index[0], arm=index[1], treatment=key, issue="replay_conflict"))
                    replacements[category, index, key] = None
                else:
                    replacements[category, index, key] = dict(
                        earlier, replay_file=str(later["path"]), replay_sha256=later["sha256"],
                    )
    return replacements


def get_prediction(category, table, replacements, image_id, arm, key):
    base = table.get((image_id, arm))
    item = replacements.get((category, (image_id, arm), key), base)
    return item if item is not None and key in item["scores"] else None


def grid_measures(grid, meta, scalar, peak):
    from fad.geometry import restore

    need(grid.dtype == np.float32 and grid.shape == meta.grid_shape(14), "invalid block-16 grid shape or precision")
    need(np.isfinite(grid).all() and np.min(grid) >= 0 and np.max(grid) <= 2, "invalid cosine score grid")
    valid = grid[meta.valid_fractions(14) > 0]
    k = (valid.size + 99) // 100
    need(abs(float(np.partition(valid, -k)[-k:].mean()) - scalar) <= 1e-5, "grid top mean disagrees with logged score")
    need(float(valid.max()) == peak, "grid peak disagrees with logged peak")
    return restore(grid, meta).clip(0, 2)


def component_coverage(labels, pixels, windows):
    x1, y1, x2, y2, side = windows
    one = np.bincount(labels[y1:y1 + side, x1:x1 + side].ravel(), minlength=len(pixels))
    two = np.bincount(labels[y2:y2 + side, x2:x2 + side].ravel(), minlength=len(pixels))
    covered = one[1:] + two[1:]
    need(np.all(covered <= pixels[1:]), "coverage exceeds component: windows overlap")
    return covered


def location(uid, native, labels=None, pixels=None):
    window = cpu_select(native, uid)[0][2:7]
    x1, y1, x2, y2, window_side = window
    peak_y, peak_x = np.unravel_index(native.argmax(), native.shape)
    flat = bool(native.max() == native.min())
    fields = dict(
        model_x1=x1, model_y1=y1, model_x2=x2, model_y2=y2, model_side=window_side,
        model_peak_x=int(peak_x), model_peak_y=int(peak_y), flat_peak=flat,
        model_peak_component=int(labels[peak_y, peak_x]) if labels is not None and not flat else None,
    )
    if labels is None:
        return fields, []
    covered = component_coverage(labels, pixels, window)
    fields["model_coverage"] = float(np.mean(2 * covered >= pixels[1:]))
    fields["model_miss"] = int(covered.sum() == 0)
    records = [
        dict(component=i, pixels=int(pixels[i]), model_covered=int(num), model_peak_here=fields["model_peak_component"] == i)
        for i, num in enumerate(covered, start=1)
    ]
    return fields, records


def calibration(category, spec, metrics, arm, key, table, replacements, manifest, audit):
    from fad.metrics import calibrate

    reference = metrics.get(key, {})
    frozen = reference.get("calibration")
    if frozen is None:
        return None
    rows = []
    for image_id in spec["cal"]:
        item = get_prediction(category, table, replacements, image_id, arm, key)
        if item is not None:
            rows.append(dict(manifest[image_id], score=item["scores"][key][0]))
    recomputed = calibrate(rows)
    if recomputed != frozen:
        # Early accepted reports retain the calibration's public subset of keys.
        same = all(recomputed.get(name) == value for name, value in frozen.items())
        if not same:
            audit.append(dict(category=category, treatment=key, issue="e001_calibration_conflict"))
            return None
    return recomputed


def component_notes(score_folder):
    source = score_folder / "components.jsonl"
    if not source.exists():
        return {}
    result = {}
    for row in jsonl(source):
        key = row["id"], row["component"]
        need(key not in result, "duplicate E001 component note")
        result[key] = row
    return result


def component_fields(note, arm, component):
    if note is None:
        return {}
    need(note["area"] == component["pixels"], "E001 component note disagrees with original mask")
    resampled = note["arms"].get(arm, {})
    return dict(
        source_contrast=note["source_contrast"], tier_contrast=resampled.get("contrast"),
        contrast_delta=resampled.get("delta"), mask_vanished=resampled.get("vanished"),
        tier_mask_pixels=resampled.get("pixels"), short_side=note["short_side"], touches_edge=note["touches_edge"],
    )


def _model_category(
    stage, category, spec, stage_spec, uid_by_e001_id, manifest, pixel_inputs, shapes,
    scores_dir, tables_here, failures, replacements,
):
    from fad.data import load_mask
    from fad.geometry import geometry

    audit, images, regions, calibrations = [], [], [], []
    model_ids = set(spec["queries"])
    query_ids = stage_spec["queries"]
    model_uids = {uid_by_e001_id[image_id] for image_id in model_ids}
    need(model_uids == set(query_ids) and len(query_ids) == len(model_uids), f"stage roster differs: {category}")
    need(stage_spec["db"] == spec["dataset"], f"stage data identity differs: {category}")
    need(stage_spec["refs"] == {
        role: uid_by_e001_id[image_id] for role, image_id in spec["refs"].items()
    }, f"stage reference identity differs: {category}")
    need(sorted(stage_spec["cal"]) == sorted(uid_by_e001_id[i] for i in spec["cal"]),
         f"stage calibration identity differs: {category}")
    class_metrics = read(scores_dir / category / "class.json")["metrics"]
    notes = component_notes(scores_dir / category)
    cases = planned_cases(spec)
    threshold_for = {}
    for arm, planned in cases.items():
        for case in planned:
            scale, role = case["reference"], case["role"]
            key = f"{arm}.{scale}.{role}.16"
            result = calibration(category, spec, class_metrics, arm, key, tables_here, replacements, manifest, audit)
            threshold = None if result is None else result["threshold"]
            threshold_for[key] = threshold
            calibrations.append(dict(
                category=category, db=spec["dataset"], arm=arm, model_scale=scale, model_role=role,
                model_ref_uid=uid_by_e001_id[spec["refs"][role]], readout=key,
                threshold=threshold, calibration=result,
            ))
    for image_id in (*spec["refs"].values(), *spec["cal"]):
        uid = uid_by_e001_id[image_id]
        bind_identity(uid, manifest[image_id], pixel_inputs[uid], shapes, ARMS)
    for image_id in spec["queries"]:
        uid = uid_by_e001_id[image_id]
        row = manifest[image_id]
        bind_identity(uid, row, pixel_inputs[uid], shapes, ARMS)
        expected_role = "confirm" if stage == "P3" else "dev"
        need(row["category"] == category and row["dataset"] == spec["dataset"] and row["role"] == expected_role,
             f"query classification differs: {uid}")
        labels, counts = None, None
        if row["label"]:
            labels, n = ndimage.label(load_mask(row), structure=np.ones((3, 3), dtype=np.uint8))
            counts = np.bincount(labels.ravel(), minlength=n + 1)
            need(counts[1:].sum() == row["mask_pixels"], f"mask area differs: {uid}")
        for arm, planned in cases.items():
            active = planned or [{"role": "ref", "reference": "M"}]
            meta = geometry(row["width"], row["height"], arm)
            grid_h, grid_w = meta.grid_shape(14)
            meta_values = asdict(meta)
            for case in active:
                scale, role = case["reference"], case["role"]
                key = f"{arm}.{scale}.{role}.16"
                item = get_prediction(category, tables_here, replacements, image_id, arm, key) if planned else None
                index = dict(uid=uid, arm=arm, model_scale=scale, model_role=role)
                base = dict(
                    **index, model_ref_uid=uid_by_e001_id[spec["refs"][role]], model_threshold=threshold_for.get(key),
                    grid_h=grid_h, grid_w=grid_w, valid_grids=int(np.count_nonzero(meta.valid_fractions(14))),
                    **{name: value for name, value in meta_values.items() if name not in {"arm", "rows"}},
                )
                if item is None:
                    if not planned:
                        reason = "readout_not_scheduled"
                    elif (category, (image_id, arm), key) in replacements:
                        reason = "replay_unavailable"
                    else:
                        reason = failures.get((image_id, arm), "readout_unavailable")
                    images.append(dict(base, model_status=reason))
                    continue
                score, peak = item["scores"][key]
                threshold = threshold_for[key]
                base.update(
                    model_score=score, model_peak_score=peak, model_opened=None if threshold is None else int(score > threshold),
                    model_margin=None if threshold is None else score - threshold,
                    model_seconds=item["seconds"], model_status="success", heatmap=item["heatmap"],
                    source_file=str(item["path"]), source_sha256=item["sha256"], attempt=item["attempt"],
                    from_stage=item["from_stage"], replay_file=item.get("replay_file"), replay_sha256=item.get("replay_sha256"),
                )
                if item["heatmap"] == "available":
                    try:
                        with np.load(item["path"], allow_pickle=False) as grids:
                            grid = grids[key]
                        native = grid_measures(grid, meta, score, peak)
                    except (KeyError, ValueError) as error:
                        base.update(model_status="grid_scalar_conflict", heatmap="grid_scalar_conflict")
                        audit.append(dict(uid=uid, category=category, treatment=key, issue=str(error)))
                    else:
                        spatial, components = location(uid, native, labels, counts)
                        base.update(spatial)
                        for region in components:
                            note = notes.get((image_id, region["component"]))
                            regions.append(dict(index, **region, **component_fields(note, arm, region)))
                images.append(base)
    return images, regions, calibrations, audit


def make_model_cache(stage, matrix, ids, stage_inputs, pixel_inputs, accepted, previous):
    uid_by_e001_id = {row["id"]: uid for uid, row in ids.items()}
    manifest = {row["id"]: row for row in ids.values()}
    scores_dir, _, _, receipt = accepted
    audit, images, regions, calibrations = [], [], [], []
    tables, failures = collect_rows(stage, matrix, accepted, manifest, audit)
    replacements = {}
    if previous is not None:
        early, _ = collect_rows("P2a", matrix, previous, manifest, audit)
        replacements = replay_sources(early, tables, audit)
        for category, spec in matrix["stages"]["P2a"].items():
            for image_id in spec["cal"] + spec["queries"]:
                for arm, cases in planned_cases(spec).items():
                    for case in cases:
                        key = f'{arm}.{case["reference"]}.{case["role"]}.16'
                        if (category, (image_id, arm), key) not in replacements:
                            replacements[category, (image_id, arm), key] = None
    work = []
    for category, spec in matrix["stages"][stage].items():
        current_ids = {*spec["queries"], *spec["cal"], *spec["refs"].values()}
        source = {image_id: manifest[image_id] for image_id in current_ids}
        anonymous = {image_id: uid_by_e001_id[image_id] for image_id in current_ids}
        verified_pixels = {uid: pixel_inputs[uid] for uid in anonymous.values()}
        replay = {key: item for key, item in replacements.items() if key[0] == category}
        work.append((
            stage, category, spec, stage_inputs[category], anonymous, source, verified_pixels,
            matrix["shapes"], scores_dir, tables[category], failures[category], replay,
        ))
    with ProcessPoolExecutor(max_workers=min(3, len(work))) as pool:
        futures = [pool.submit(_model_category, *args) for args in work]
        for future in futures:
            model, located, thresholds, issues = future.result()
            images.extend(model)
            regions.extend(located)
            calibrations.extend(thresholds)
            audit.extend(issues)
    return (
        pd.DataFrame(images, columns=MODEL_FIELDS),
        pd.DataFrame(regions, columns=REGION_MODEL_FIELDS),
        dict(stage=stage, trace=receipt, replay_trace=None if previous is None else previous[3],
             calibrations=calibrations, issues=audit),
    )


def precompute(stage, e002_inputs=None):
    parent, matrix, ids, stage_inputs, pixels, versions = parent_context(stage, e002_inputs)
    accepted = accepted_parent(parent, stage, versions)
    if accepted is None:
        return None, None, dict(stage=stage, status="accepted_parent_pending", versions=versions), ids, stage_inputs, pixels
    previous = accepted_parent(parent, "P2a", versions) if stage == "P2b" else None
    need(stage != "P2b" or previous is not None, "P2b replay requires the accepted P2a evidence")
    anchors = dict(versions, stage_receipt=accepted[3], replay_receipt=None if previous is None else previous[3])
    key = digest(anchors)
    cache = ROOT / "cross-cache"
    cache.mkdir(exist_ok=True)
    result = cache / f"{stage}-{key}"
    if not result.is_dir():
        with TemporaryDirectory(dir=cache, prefix=f"{stage}-tmp-") as tmp:
            local = Path(tmp) / "result"
            local.mkdir()
            images, regions, receipt = make_model_cache(stage, matrix, ids, stage_inputs, pixels, accepted, previous)
            images.to_pickle(local / "model_images.pkl")
            regions.to_pickle(local / "model_regions.pkl")
            write(local / "receipt.json", dict(receipt, versions=anchors))
            write(local / "hashes.json", {
                name: sha(local / name) for name in ["model_images.pkl", "model_regions.pkl", "receipt.json"]
            })
            try:
                os.rename(local, result)
            except OSError:
                if not result.is_dir():
                    raise
    for name, expected in read(result / "hashes.json").items():
        checked(existing_file(result, name), expected)
    receipt = read(result / "receipt.json")
    need(receipt["versions"] == anchors, "cache references the wrong E001 acceptance")
    return (
        pd.read_pickle(result / "model_images.pkl"), pd.read_pickle(result / "model_regions.pkl"),
        dict(receipt, cache=str(result), cache_hashes=sha(result / "hashes.json")), ids, stage_inputs, pixels,
    )


def roster(ids, stage_inputs, pixels):
    records = []
    kinds = ("normal", "tiny", "other")
    strata = {}
    for spec in stage_inputs.values():
        for uid in spec["queries"]:
            row = ids[uid]
            strata[row["group"]] = max(strata.get(row["group"], "normal"), kind_for(row), key=kinds.index)
    for category, spec in stage_inputs.items():
        for uid in spec["queries"]:
            row = ids[uid]
            for arm in ARMS:
                shape = pixels[uid]["shapes"][arm]
                records.append(dict(
                    uid=uid, arm=arm, db=spec["db"], category=category,
                    role=row["role"], group=row["group"], light="C1" if row["dataset"] == "real" else row["lighting"],
                    view=row.get("camera"), source_lighting=row.get("source_lighting", row["lighting"]),
                    kind=kind_for(row), stratum=strata[row["group"]],
                    original_w=row["width"], original_h=row["height"],
                    gt_pixels=row["mask_pixels"], gt_sha256=row["mask_sha256"],
                    file_sha256=row["file_sha256"], rgb_sha256=row["rgb_sha256"],
                    signal_rgb_sha256=shape["rgb"], signal_w=shape["width"], signal_h=shape["height"],
                    historical_exposure=row.get("historical_exposure"),
                ))
    return pd.DataFrame(records)


def desired_signal(stage, stage_inputs):
    if stage == "P3":
        lock = read(ROOT / "stages/P2b/candidate-lock.json")
        methods = {arm: set() for arm in ARMS}
        for pair in lock["comparisons"]:
            chosen = methods[pair["arm"]]
            chosen.update((pair["candidate"], pair["opponent"]))
            if pair["family"] == "R":
                chosen.update(("R01", "R02"))
            elif pair["candidate"] == "Q10":
                chosen.add("Q03")
    else:
        methods = dict.fromkeys(ARMS, set(BASE))
    expected, skipped = [], []
    for category, spec in stage_inputs.items():
        for arm, selected in methods.items():
            for method in sorted(selected):
                expected.extend(dict(uid=uid, arm=arm, method=method, ref="main") for uid in spec["queries"])
                if stage == "P2b" and method.startswith("R"):
                    for alt in ("ref2", "ref3", "M"):
                        if alt == "M" and arm == "M":
                            continue
                        if alt != "M" and alt not in spec["refs"]:
                            skipped.append(dict(category=category, arm=arm, method=method, ref=alt, reason="reference_unavailable"))
                            continue
                        expected.extend(dict(uid=uid, arm=arm, method=method, ref=alt) for uid in spec["queries"])
    return pd.DataFrame(expected, columns=IMAGE_KEY), skipped


def seal_support(stage, images, regions, identities, expected):
    """Isolate identity conflicts, duplicate keys and score failures by method and ID."""
    needed = {
        *IMAGE_KEY, "db", "category", "group", "light", "kind", "area", "hot", "coverage",
        "miss", "score", "threshold", "opened", "regions", "pixels", "x1", "y1", "x2", "y2", "side",
    }
    need(needed <= set(images), f"E002 image score columns missing: {sorted(needed-set(images))}")
    wanted = images["method"].isin(BASE) & images["area"].eq(10) & images["hot"].eq(1.0)
    supported = {"main", "ref2", "ref3", "M"} if stage == "P2b" else {"main"}
    table = images.loc[wanted & images["ref"].isin(supported)].copy()
    numeric = ("coverage", "miss", "score", "threshold", "opened", "regions", "pixels", "x1", "y1", "x2", "y2", "side")
    for name in numeric:
        table[name] = pd.to_numeric(table[name], errors="raise").astype(float)
    # Existing M-arm main records implement the fixed-M sensitivity arm exactly.
    if stage == "P2b":
        table = table.loc[~(table["arm"].eq("M") & table["ref"].eq("M"))]
    duplicate = table.duplicated(IMAGE_KEY, keep=False)
    issues = table.loc[duplicate, IMAGE_KEY].assign(issue="duplicate_e002_image")
    table = table.loc[~duplicate]
    valid = expected.merge(table, on=IMAGE_KEY, how="outer", indicator=True, validate="one_to_one")
    foreign = valid["_merge"].eq("right_only")
    issues = pd.concat([issues, valid.loc[foreign, IMAGE_KEY].assign(issue="e002_only_sample")])
    valid = valid.loc[~foreign].drop(columns="_merge")
    compare = valid.merge(identities, on=["uid", "arm"], suffixes=("_signal", ""), validate="many_to_one")
    has_score = np.isfinite(compare["score"])
    conflict = pd.Series(False, index=compare.index)
    for name in ("db", "category", "group", "light", "kind"):
        conflict |= has_score & compare[f"{name}_signal"].ne(compare[name])
    conflict |= has_score & compare["pixels"].ne(compare["gt_pixels"])
    if "stratum_signal" in compare:
        conflict |= has_score & compare["stratum_signal"].ne(compare["stratum"])
    available_gate = has_score & compare["threshold"].notna()
    conflict |= available_gate & compare["opened"].ne(compare["score"].gt(compare["threshold"]))
    conflict |= has_score & compare["threshold"].isna() & compare["opened"].notna()
    s = compare["side"]
    planned_sides = {
        (w, h): side(w, h, 10) for w, h in compare[["original_w", "original_h"]].drop_duplicates().itertuples(index=False)
    }
    required = [planned_sides[w, h] for w, h in zip(compare["original_w"], compare["original_h"])]
    x1, x2, y1, y2 = [compare[key] for key in ("x1", "x2", "y1", "y2")]
    valid_windows = (
        s.eq(required) & (x1 >= 0) & (x2 >= 0) & (y1 >= 0) & (y2 >= 0)
        & (np.maximum(x1, x2) + s <= compare["original_w"])
        & (np.maximum(y1, y2) + s <= compare["original_h"])
        & ((x1-x2).abs().ge(s) | (y1-y2).abs().ge(s))
    )
    conflict |= has_score & ~valid_windows
    issues = pd.concat([issues, compare.loc[conflict, IMAGE_KEY].assign(issue="e002_identity_or_score_conflict")])
    compare["signal_status"] = np.select(
        [conflict, has_score], ["conflict", "success"], default="failed_or_missing",
    )
    need(set([*IMAGE_KEY, "area", "hot", "component", "covered", "pixels", "ratio"]) <= set(regions), "region score schema incomplete")
    region_rows = regions.loc[
        regions["method"].isin(BASE) & regions["area"].eq(10) & regions["hot"].eq(1.0)
        & regions["ref"].isin(supported)
    ].copy()
    component_key = IMAGE_KEY + ["component"]
    for name in ("component", "pixels", "covered", "ratio"):
        region_rows[name] = pd.to_numeric(region_rows[name], errors="raise").astype(float)
    region_rows = region_rows.merge(expected, on=IMAGE_KEY, validate="many_to_one")
    dup = region_rows.duplicated(component_key, keep=False)
    no_integers = (region_rows[["component", "pixels", "covered"]] % 1).ne(0).any(axis=1)
    invalid = (
        no_integers | (region_rows["pixels"] < 1) | (region_rows["covered"] < 0)
        | (region_rows["covered"] > region_rows["pixels"]) | (region_rows["component"] < 1)
        | ~np.isclose(region_rows["covered"] / region_rows["pixels"], region_rows["ratio"], equal_nan=False)
    )
    audited = pd.concat([
        issues,
        region_rows.loc[dup, component_key].assign(issue="duplicate_e002_region"),
        region_rows.loc[invalid, component_key].assign(issue="invalid_e002_region"),
    ], ignore_index=True)
    region_rows = region_rows.loc[~(dup | invalid)].copy()
    region_rows = region_rows.astype({column: "int64" for column in ("component", "pixels", "covered")})
    by_image = region_rows.assign(signal_region_ok=2 * region_rows["covered"] >= region_rows["pixels"]).groupby(
        IMAGE_KEY, observed=True, sort=False,
    ).agg(components=("component", "size"), component_pixels=("pixels", "sum"),
          covered_sum=("covered", "sum"), signal_coverage=("signal_region_ok", "mean")).reset_index()
    compare = compare.merge(by_image, on=IMAGE_KEY, how="left", validate="one_to_one")
    positive = compare["kind"].ne("normal") & compare["signal_status"].eq("success")
    region_conflict = positive & (
        compare["components"].ne(compare["regions"])
        | compare["component_pixels"].ne(compare["gt_pixels"])
        | ~np.isclose(compare["signal_coverage"], compare["coverage"], equal_nan=False)
        | compare["covered_sum"].eq(0).ne(compare["miss"])
    )
    audited = pd.concat([
        audited, compare.loc[region_conflict, IMAGE_KEY].assign(issue="e002_region_image_mismatch"),
    ], ignore_index=True)
    compare.loc[region_conflict, "signal_status"] = "conflict"
    return compare.drop(columns=[key for key in compare if key.endswith("_signal")]), region_rows, audited


def candidate_pairs(stage, signal, stage_inputs):
    rows = []
    supported = {
        (category, ref): uid for category, spec in stage_inputs.items() for ref, uid in spec["refs"].items()
    }
    main = signal.loc[signal["ref"].eq("main")].copy()
    rows.append(main.assign(comparison="fixed_model_M", model_scale="M", model_role="ref"))
    r_main = main.loc[main["method"].str.startswith("R")]
    rows.append(r_main.assign(comparison="matched_scale", model_scale=r_main["arm"], model_role="ref"))
    if stage == "P2b":
        fixed = pd.concat([
            signal.loc[signal["ref"].eq("M")],
            r_main.loc[r_main["arm"].eq("M")],
        ])
        rows.append(fixed.assign(comparison="fixed_reference_M_both", model_scale="M", model_role="ref"))
        alternate = signal.loc[signal["ref"].isin(("ref2", "ref3"))]
        rows.append(alternate.assign(comparison="alternate_reference_id", model_scale="M", model_role=alternate["ref"]))
    pairs = pd.concat(rows, ignore_index=True)
    roles = pairs["ref"].replace({"main": "ref", "M": "ref"})
    ref_uids = [supported.get((cat, role)) for cat, role in zip(pairs["category"], roles)]
    has_ref = pairs["method"].str.startswith("R")
    pairs["signal_ref_uid"] = [uid if available else None for uid, available in zip(ref_uids, has_ref)]
    pairs["signal_scale"] = pairs["arm"].where(has_ref)
    pairs.loc[pairs["ref"].eq("M"), "signal_scale"] = "M"
    return pairs


def join_panels(stage, signal, signal_regions, model, model_regions, stage_inputs):
    need(not model.duplicated(MODEL_KEY).any(), "model cache includes duplicate readouts")
    pairs = candidate_pairs(stage, signal, stage_inputs).merge(
        model, how="left", on=MODEL_KEY, validate="many_to_one",
    )
    for name in ("model_score", "model_threshold", "model_margin", "model_opened", "model_coverage", "model_miss"):
        pairs[name] = pd.to_numeric(pairs[name], errors="raise").astype(float)
    pairs["model_status"] = pairs["model_status"].fillna("readout_not_scheduled")
    pairs["joint_success"] = pairs["model_status"].eq("success") & pairs["signal_status"].eq("success")
    pair_ref_equal = pairs["signal_ref_uid"].notna() & pairs["signal_ref_uid"].eq(pairs["model_ref_uid"])
    needs_match = pairs["comparison"].isin({"matched_scale", "fixed_reference_M_both", "alternate_reference_id"})
    bad_ref = pairs["joint_success"] & needs_match & ~pair_ref_equal
    pairs.loc[bad_ref, "joint_success"] = False
    pairs.loc[bad_ref, "model_status"] = "reference_identity_conflict"
    pairs["reference_id_equal"] = pair_ref_equal.where(pairs["signal_ref_uid"].notna())
    pairs["signal_margin"] = pairs["score"] - pairs["threshold"]
    pairs["signal_family"] = pairs["method"].str[0]
    pairs["spatial_success"] = pairs["joint_success"] & pairs["heatmap"].eq("available")
    pairs["paired_gate"] = pairs["joint_success"] & pairs["opened"].notna() & pairs["model_opened"].notna()
    pairs["loc_status"] = np.where(
        pairs["kind"].ne("normal") & pairs["spatial_success"],
        (pairs["coverage"].gt(0).astype(int) + 2 * pairs["model_coverage"].gt(0).astype(int)).map(JOINT),
        None,
    )
    pairs["gate_status"] = np.where(
        pairs["paired_gate"],
        (pairs["opened"].eq(1).astype(int) + 2 * pairs["model_opened"].eq(1).astype(int)).map(JOINT),
        None,
    )
    eligible = pairs.loc[pairs["spatial_success"] & pairs["kind"].ne("normal")]
    selected_fields = [*IMAGE_KEY, "comparison", "db", "category", "kind", "group", "model_role", "model_scale", "model_opened"]
    spatial = eligible[selected_fields].merge(signal_regions, how="inner", on=IMAGE_KEY, validate="many_to_many")
    spatial = spatial.merge(
        model_regions, how="outer", on=[*MODEL_KEY, "component"], suffixes=("_signal", ""),
        indicator=True, validate="many_to_one",
    )
    both = spatial["_merge"].eq("both")
    conflict = spatial["_merge"].eq("left_only") | (both & spatial["pixels_signal"].ne(spatial["pixels"]))
    affected = spatial.loc[conflict, [*IMAGE_KEY, "comparison"]].drop_duplicates()
    if len(affected):
        affected["isolate"] = True
        pairs = pairs.merge(affected, how="left", on=[*IMAGE_KEY, "comparison"], validate="one_to_one")
        bad = pairs.pop("isolate").eq(True)
        pairs.loc[bad, "spatial_success"] = False
        pairs.loc[bad, ["loc_status", "gate_status"]] = None
        pairs.loc[bad, "model_status"] = "component_identity_conflict"
        pairs.loc[bad, ["joint_success", "paired_gate"]] = False
        spatial = spatial.merge(affected, how="left", on=[*IMAGE_KEY, "comparison"], validate="many_to_one")
        both = spatial["_merge"].eq("both") & spatial.pop("isolate").ne(True)
    spatial = spatial.loc[both].drop(columns=["_merge", "pixels_signal"])
    signal_hit = 2 * spatial["covered"] >= spatial["pixels"]
    model_hit = 2 * spatial["model_covered"] >= spatial["pixels"]
    spatial["location"] = (signal_hit.astype(int) + 2 * model_hit.astype(int)).map(JOINT)
    spatial["same_defect_as_model_peak"] = spatial["model_peak_here"] & signal_hit
    return pairs, spatial


def _mean(series):
    series = series.dropna()
    return float(series.mean()) if len(series) else None


def _equal_group_mean(frame, field):
    return _mean(frame.groupby("group", sort=False, observed=True)[field].mean())


def _count_by_category(frame, field, n_groups=True):
    counts = {}
    for category in JOINT.values():
        selected = frame.loc[frame[field].eq(category)]
        counts[category] = len(selected)
        if n_groups:
            counts[f"{category}_groups"] = selected["group"].nunique()
    return counts


def location_summary(pairs, spatial):
    keys = ["comparison", *CROSS_GROUP]
    region_groups = {
        key: rows
        for key, rows in spatial.groupby(keys, observed=True, sort=False)
    }
    results = []
    for key, rows in pairs.loc[pairs["kind"].ne("normal")].groupby(keys, sort=False, observed=True):
        shared = rows.loc[rows["spatial_success"]].rename(columns={"loc_status": "location"})
        parts = region_groups.get(key, spatial.iloc[:0])
        same_peak = parts.loc[parts["same_defect_as_model_peak"]]
        results.append(dict(
            zip(keys, key), planned_images=len(rows), jointly_successful_images=int(rows["joint_success"].sum()),
            localized_images=len(shared), localized_groups=shared["group"].nunique(),
            regions=len(parts), signal_half_coverage=_equal_group_mean(shared, "coverage"),
            model_half_coverage=_equal_group_mean(shared, "model_coverage"),
            signal_fully_missed_images=int(shared["miss"].sum()),
            model_fully_missed_images=int(shared["model_miss"].sum()),
            **{f"images_{k}": v for k, v in _count_by_category(shared, "location").items()},
            **{f"regions_{k}": v for k, v in _count_by_category(parts, "location").items()},
            regions_with_model_peak=int(parts["model_peak_here"].sum()), same_defect_as_peak=len(same_peak),
            same_peak_images=same_peak["uid"].nunique(), same_peak_groups=same_peak["group"].nunique(),
        ))
    return pd.DataFrame(results)


def tiny_by_model_detection(pairs):
    columns = ["comparison", *CROSS_GROUP[:-1]]
    results = []
    common = pairs.loc[pairs["joint_success"] & pairs["kind"].eq("tiny")].copy()
    common["model_detection"] = common["model_opened"].map({0: "missed", 1: "detected"}).fillna("missing_model_threshold")
    keys = [*columns, "model_detection"]
    for key, rows in common.groupby(keys, sort=False, observed=True):
        results.append(dict(
            zip(keys, key), images=len(rows), groups=rows["group"].nunique(),
            regions=int(rows["regions"].sum()), signal_half_coverage=_equal_group_mean(rows, "coverage"),
            signal_fully_missed_images=int(rows["miss"].sum()),
            signal_score_mean=_mean(rows["score"]), signal_margin_mean=_mean(rows["signal_margin"]),
            model_score_mean=_mean(rows["model_score"]), model_margin_mean=_mean(rows["model_margin"]),
        ))
    return pd.DataFrame(results)


def resolution_transitions(pairs):
    subset = pairs.loc[
        pairs["comparison"].eq("fixed_model_M") & pairs["kind"].eq("tiny")
        & pairs["joint_success"] & pairs["model_opened"].notna()
    ]
    keys = ["uid", "db", "category", "group", "method", "ref"]
    numeric = ["coverage", "miss", "model_opened", "model_score", "model_threshold", "model_margin", "score", "threshold", "signal_margin"]
    all_rows = []
    for low, high in TIER_PAIRS:
        before = subset.loc[subset["arm"].eq(low), keys + numeric]
        after = subset.loc[subset["arm"].eq(high), keys + numeric]
        paired = before.merge(after, on=keys, suffixes=("_low", "_high"), validate="one_to_one")
        if paired.empty:
            continue
        states = paired["model_opened_low"].astype(int) + 2 * paired["model_opened_high"].astype(int)
        paired["transition"] = states.map(TRANSITION)
        paired["coverage_delta"] = paired["coverage_high"] - paired["coverage_low"]
        paired["low"] = low
        paired["high"] = high
        all_rows.append(paired)
    if not all_rows:
        return pd.DataFrame(columns=keys + ["low", "high", "transition"]), pd.DataFrame()
    details = pd.concat(all_rows, ignore_index=True)
    results = []
    summary_keys = ["db", "category", "method", "ref", "low", "high"]
    for key, rows in details.groupby(summary_keys, sort=False, observed=True):
        for transition in TRANSITION.values():
            selection = rows.loc[rows["transition"].eq(transition)]
            results.append(dict(
                zip(summary_keys, key), transition=transition, images=len(selection),
                groups=selection["group"].nunique(),
                low_half_coverage=_equal_group_mean(selection, "coverage_low"),
                high_half_coverage=_equal_group_mean(selection, "coverage_high"),
                coverage_delta=_equal_group_mean(selection, "coverage_delta"),
                low_fully_missed_images=int(selection["miss_low"].sum()),
                high_fully_missed_images=int(selection["miss_high"].sum()),
                **{f"{field}_{end}_mean": _mean(selection[f"{field}_{end}"])
                   for field in numeric if field not in {"coverage", "miss", "model_opened"}
                   for end in ("low", "high")},
            ))
    return details, pd.DataFrame(results)


def normal_joint(pairs):
    keys = ["comparison", *CROSS_GROUP[:-1]]
    results = []
    for key, rows in pairs.loc[pairs["kind"].eq("normal")].groupby(keys, sort=False, observed=True):
        valid = rows.loc[rows["paired_gate"]]
        any_open = valid.groupby("group", observed=True)[["model_opened", "opened"]].max()
        any_open["gate_status"] = (any_open["opened"].astype(int) + 2 * any_open["model_opened"].astype(int)).map(JOINT)
        results.append(dict(
            zip(keys, key), planned_normals=len(rows), paired_normal_images=len(valid),
            paired_normal_groups=valid["group"].nunique(),
            same_image_shared_false_open_groups=valid.loc[valid["gate_status"].eq("both"), "group"].nunique(),
            **{f"images_{k}": v for k, v in _count_by_category(valid, "gate_status", False).items()},
            **{f"groups_{k}": v for k, v in _count_by_category(any_open, "gate_status", False).items()},
        ))
    return pd.DataFrame(results)


def score_rank_metrics(values, labels):
    """Average-rank AUROC and grouped-tie average precision."""
    values, labels = np.asarray(values), np.asarray(labels, dtype=bool)
    n1 = int(labels.sum())
    n0 = len(labels) - n1
    if not (n1 and n0):
        return None, None
    ranks = rankdata(values, method="average")
    auc = (ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)
    order = np.argsort(-values, kind="stable")
    ends = np.flatnonzero(np.r_[values[order][1:] != values[order][:-1], True])
    n_positive = labels[order].cumsum()[ends]
    ap = np.dot(np.diff(np.r_[0, n_positive]), n_positive / (ends + 1)) / n1
    return float(auc), float(ap)


def threshold_readouts(pairs):
    keys = ["comparison", *CROSS_GROUP[:-1]]
    columns = ["score", "threshold", "signal_margin", "model_score", "model_threshold", "model_margin"]
    results = []
    for key, rows in pairs.groupby(keys, sort=False, observed=True):
        common = rows.loc[rows["joint_success"]]
        for name, selected in (
            ("all_abnormal", common), ("tiny", common.loc[common["kind"].isin({"normal", "tiny"})]),
        ):
            abnormal = selected["kind"].ne("normal")
            signal_auc, signal_ap = score_rank_metrics(selected["score"], abnormal)
            model_auc, model_ap = score_rank_metrics(selected["model_score"], abnormal)
            results.append(dict(
                zip(keys, key), endpoint=name, images=len(selected), groups=selected["group"].nunique(),
                abnormal=int(abnormal.sum()), normal=int((~abnormal).sum()),
                signal_missing_threshold=int(selected["threshold"].isna().sum()),
                model_missing_threshold=int(selected["model_threshold"].isna().sum()),
                signal_auc=signal_auc, signal_ap=signal_ap, model_auc=model_auc, model_ap=model_ap,
                **{f"{field}_mean": _mean(selected[field]) for field in columns},
            ))
    return pd.DataFrame(results)


def alternate_refs(stage, signal, stage_inputs):
    if stage != "P2b":
        return pd.DataFrame()
    rows = []
    good = signal.loc[signal["method"].str.startswith("R") & signal["signal_status"].eq("success")]
    keys = ["uid", "db", "category", "group", "arm", "method", "kind"]
    reference = good.loc[good["ref"].eq("main"), keys + ["coverage", "miss", "threshold", "opened"]]
    for ref in ("ref2", "ref3", "M"):
        alternate = good.loc[good["ref"].eq(ref), keys + ["coverage", "miss", "threshold", "opened"]]
        if ref == "M":
            alternate = pd.concat([alternate, reference.loc[reference["arm"].eq("M")]])
        common = reference.merge(alternate, on=keys, suffixes=("_main", "_alt"), validate="one_to_one")
        for key, selected in common.groupby(["db", "category", "arm", "method", "kind"], sort=False, observed=True):
            db, category, arm, method, kind = key
            selected = selected.assign(delta=selected["coverage_alt"] - selected["coverage_main"])
            rows.append(dict(
                db=db, category=category, arm=arm, method=method, kind=kind, ref=ref,
                ref_uid=stage_inputs[category]["refs"].get("ref" if ref == "M" else ref),
                reused_main=ref == arm == "M", images=len(selected), groups=selected["group"].nunique(),
                coverage_main=_equal_group_mean(selected, "coverage_main"),
                coverage_alt=_equal_group_mean(selected, "coverage_alt"),
                coverage_delta=_equal_group_mean(selected, "delta"),
                completely_missed_main=int(selected["miss_main"].sum()),
                completely_missed_alt=int(selected["miss_alt"].sum()),
                threshold_main=_mean(selected["threshold_main"]), threshold_alt=_mean(selected["threshold_alt"]),
                opened_main=int(selected["opened_main"].sum()), opened_alt=int(selected["opened_alt"].sum()),
                gate_available_main=int(selected["opened_main"].notna().sum()),
                gate_available_alt=int(selected["opened_alt"].notna().sum()),
            ))
    return pd.DataFrame(rows)


def audit_summary(pairs):
    keys = ["comparison", *CROSS_GROUP[:-1]]
    return pd.DataFrame([
        dict(
            zip(keys, key), planned=len(frame), jointly_successful=int(frame["joint_success"].sum()),
            signal_only=int((frame["signal_status"].eq("success") & frame["model_status"].ne("success")).sum()),
            model_only=int((frame["model_status"].eq("success") & frame["signal_status"].ne("success")).sum()),
            both_failed=int((frame["signal_status"].ne("success") & frame["model_status"].ne("success")).sum()),
            signal_missing_threshold=int((frame["joint_success"] & frame["threshold"].isna()).sum()),
            model_missing_threshold=int((frame["joint_success"] & frame["model_threshold"].isna()).sum()),
            model_missing_heatmap=int((frame["joint_success"] & frame["heatmap"].ne("available")).sum()),
        )
        for key, frame in pairs.groupby(keys, sort=False, observed=True)
    ])


def run(stage, input_dir, out):
    score, inputs = e002_gate(stage, input_dir)
    model, model_regions, parent_receipt, ids, stage_inputs, pixels = precompute(stage, inputs)
    out.mkdir(parents=True, exist_ok=True)
    if model is None:
        output = dict(parent_receipt, e002_score=str(input_dir / "score.json"))
        write(out / "cross.json", output)
        return output
    identity = roster(ids, stage_inputs, pixels)
    expected, skipped = desired_signal(stage, stage_inputs)
    frames = {name: pd.read_pickle(checked(input_dir / name, score["files"][name]))
              for name in ("images.pkl", "regions.pkl")}
    signal, signal_regions, row_audit = seal_support(
        stage, frames["images.pkl"], frames["regions.pkl"], identity, expected,
    )
    pairs, spatial = join_panels(stage, signal, signal_regions, model, model_regions, stage_inputs)
    transitions, transition_summary = resolution_transitions(pairs)
    outputs = dict(
        audit=audit_summary(pairs), complementarity=location_summary(pairs, spatial),
        tiny_by_model_detection=tiny_by_model_detection(pairs), transitions=transition_summary,
        normal_joint=normal_joint(pairs), thresholds=threshold_readouts(pairs),
        alternate_reference=alternate_refs(stage, signal, stage_inputs),
    )
    checksums = {}
    for name, data in outputs.items():
        path = out / f"{name}.csv"
        data.to_csv(path, index=False)
        checksums[path.name] = sha(path)
    for name, data in (
        ("images", pairs), ("regions", spatial), ("transitions_detail", transitions), ("join_issues", row_audit),
    ):
        path = out / f"{name}.pkl"
        data.to_pickle(path)
        checksums[path.name] = sha(path)
    # Keep task and row-level issues under the execution tree with the full audit.
    parent_issues = parent_receipt.pop("issues")
    write(out / "parent_issues.json", parent_issues)
    checksums["parent_issues.json"] = sha(out / "parent_issues.json")
    summary = dict(
        status="passed", stage=stage, parent=parent_receipt,
        score_uri=str(input_dir / "score.json"), score_sha256=sha(input_dir / "score.json"),
        e002_score_protocol=score.get("protocol"), e002_score_source=score.get("source"),
        score_files={name: score["files"][name] for name in ("images.pkl", "regions.pkl")},
        dataset_manifest=parent_receipt["versions"]["manifest"], expected_signal=len(expected),
        image_pairs=len(pairs), joint_success=int(pairs["joint_success"].sum()),
        spatial_pairs=int(pairs["spatial_success"].sum()), region_pairs=len(spatial),
        e002_issues=dict(Counter(row_audit["issue"])),
        e001_issues=dict(Counter(issue["issue"] for issue in parent_issues)),
        model_status_counts=dict(Counter(pairs["model_status"])),
        signal_status_counts=dict(Counter(pairs["signal_status"])),
        skipped_references=skipped, files=checksums,
    )
    write(out / "cross.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("P2a", "P2b", "P3"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--precompute", action="store_true", help="precompute only accepted E001 DEV model evidence")
    args = parser.parse_args()
    if args.precompute:
        if args.stage == "P3" or args.input is not None or args.out is not None:
            parser.error("precompute accepts only P2a/P2b and no E002 score paths")
        model, regions, evidence, _, _, _ = precompute(args.stage)
        summary = dict(
            stage=args.stage, status=evidence.get("status", "passed"), cache=evidence.get("cache"),
            images=None if model is None else len(model), regions=None if regions is None else len(regions),
        )
    else:
        if args.input is None or args.out is None:
            parser.error("pass both --input and --out after E002 scoring")
        out = args.out.resolve()
        source = args.input.resolve()
        need(out.is_relative_to(ROOT.resolve()) and source.is_relative_to(ROOT.resolve()) and out != source,
             "cross analysis must stay under the E002 execution tree")
        summary = run(args.stage, source, out)
    print(json.dumps({k: summary[k] for k in ("stage", "status")}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
