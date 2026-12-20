"""Freeze design and normal calibration records from the audited Real-IAD release."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .questions import (BINARY_PROMPT, DEFECT_LABELS, OPTIONS, fingerprint, labels,
                        make_controls, make_questions, model_request, order_key)


REVISION = "6713deac4c5fb286c2139b2d674258a25af5ddde"
NATIVE_SIZE = (1024, 1024)
ROLES = {"design", "calibration"}
SEED = 42
PAIR_LIMIT = 4
CALIBRATION_LIMIT = 10
CALIBRATION_REPEATS = 3
CAMERAS = {"C1", "C2", "C3", "C4", "C5"}


def _digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_catalog(paths):
    views, owners = {}, {}
    for path in paths:
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                role = row["role"]
                if role not in ROLES:
                    continue
                group, category = row["group_id"], row["category"]
                view = row["view_id"]
                if view in views or view != row["image_member"] or row["camera"] not in CAMERAS:
                    raise ValueError(f"invalid or repeated archived view: {view}")
                for key in ("group_id", "object_id", "source_sha256", "rgb_sha256"):
                    if row[key] is None:
                        continue
                    owner = (role, category, group)
                    if owners.setdefault((key, row[key]), owner) != owner:
                        raise ValueError(f"incompatible audited membership for {key}: {view}")
                views[view] = row
    if {row["role"] for row in views.values()} != ROLES:
        raise ValueError("both design and calibration rows are required")
    return views


def _s0_groups(path, views):
    subset = json.loads(path.read_bytes())["design"]
    if not isinstance(subset, list) or len(subset) != 512 or len(set(subset)) != len(subset):
        raise ValueError("expected the frozen S0 design inventory of 512 distinct views")
    if any(view not in views or views[view]["role"] != "design" for view in subset):
        raise ValueError("S0 design inventory does not match the scoped catalog")
    groups = {views[view]["group_id"] for view in subset}
    if len(groups) != len(subset):
        raise ValueError("S0 design inventory repeats a physical group")
    return groups


def _area_bin(row):
    pixels = row["mask_pixels"]
    if type(pixels) is not int or not 0 < pixels <= NATIVE_SIZE[0] * NATIVE_SIZE[1]:
        raise ValueError(f"invalid audited mask area: {row['view_id']}")
    return "tiny" if pixels * 400 < NATIVE_SIZE[0] * NATIVE_SIZE[1] else "larger"


def _pair_candidates(rows, *, seed):
    states = defaultdict(set)
    by_view = {}
    for row in rows:
        states[row["group_id"]].add(row["object_defect_code"] == "OK")
        state = row["visibility"]
        if state not in {"normal", "visible"}:
            continue
        stratum = _area_bin(row) if state == "visible" else "normal"
        key = row["group_id"], state, row["camera"], stratum
        rank = order_key(seed, "view", row["view_id"])
        if key not in by_view or rank < by_view[key][0]:
            by_view[key] = rank, row
    candidates = defaultdict(list)
    mixed = {group for group, values in states.items() if len(values) > 1}
    for (group, state, camera, _), (_, row) in by_view.items():
        if group not in mixed:
            candidates[camera, state].append(row)
    pairs = [(visible, normal) for camera in sorted(CAMERAS)
             for visible in candidates[camera, "visible"] for normal in candidates[camera, "normal"]]
    return pairs, mixed


def _capacity(pairs, limit):
    """Find up to limit independent matches to avoid a greedy loss of cohort size."""
    if not limit:
        return 0
    adjacent = defaultdict(set)
    for visible, normal in pairs:
        adjacent[visible["group_id"]].add(normal["group_id"])
    assigned = {}

    def augment(positive, reached):
        for negative in sorted(adjacent[positive] - reached):
            if negative in reached:
                continue
            reached.add(negative)
            if negative not in assigned or augment(assigned[negative], reached):
                assigned[negative] = positive
                return True
        return False

    for positive in sorted(adjacent):
        if augment(positive, set()) and len(assigned) == limit:
            break
    return len(assigned)


def _pick_pairs(candidates, count, *, seed, s0_groups, avoid=()):
    """Prefer independent pairs while preserving attainable per-category cardinality."""
    selected, cameras, areas = [], Counter(), Counter()
    remaining = candidates
    goal = _capacity(remaining, count)
    avoid, s0_groups = set(avoid), set(s0_groups)
    for _ in range(goal):
        def rank(pair):
            visible, normal = pair
            groups = {visible["group_id"], normal["group_id"]}
            camera, area = cameras[visible["camera"]], areas[_area_bin(visible)]
            return (len(groups & avoid), len(groups & s0_groups), camera + area, camera, area,
                    order_key(seed, "pair", visible["view_id"], normal["view_id"]))

        for pair in sorted(remaining, key=rank):
            groups = {row["group_id"] for row in pair}
            tail = [other for other in remaining if all(row["group_id"] not in groups for row in other)]
            still_needed = goal - len(selected) - 1
            if _capacity(tail, still_needed) == still_needed:
                visible, _ = pair
                selected.append(pair)
                cameras[visible["camera"]] += 1
                areas[_area_bin(visible)] += 1
                remaining = tail
                break
    return selected


def _calibration(rows, *, seed):
    anomaly_groups = {r["group_id"] for r in rows if r["object_defect_code"] != "OK"}
    eligible = [r for r in rows if r["visibility"] == "normal" and r["group_id"] not in anomaly_groups]
    picks, cameras, used = [], Counter(), set()
    for _ in range(CALIBRATION_LIMIT):
        choices = [r for r in eligible if r["group_id"] not in used]
        if not choices:
            break
        row = min(choices, key=lambda r: (cameras[r["camera"]], order_key(seed, "calibration", r["view_id"])))
        picks.append(row)
        used.add(row["group_id"])
        cameras[row["camera"]] += 1
    return picks


def select_cohorts(views, s0_groups, *, seed=SEED):
    by_category = defaultdict(list)
    for row in views.values():
        by_category[row["category"], row["role"]].append(row)
    design, quick, manual, calibration = [], [], [], []
    details = {}
    ordered = sorted({key[0] for key in by_category}, key=lambda cat: order_key(seed, "category", cat))
    if len(ordered) != 24:
        raise ValueError(f"expected 24 scoped categories, got {len(ordered)}")
    pools = {}
    for category in ordered:
        candidates, mixed = _pair_candidates(by_category[category, "design"], seed=seed)
        pairs = _pick_pairs(candidates, PAIR_LIMIT, seed=seed, s0_groups=s0_groups)
        design.extend(pairs)
        if pairs and len(quick) < PAIR_LIMIT:
            quick.append(pairs[0])
        normals = _calibration(by_category[category, "calibration"], seed=seed)
        calibration.extend(normals)
        pools[category] = candidates
        details[category] = dict(design_pairs=len(pairs), design_pair_target=PAIR_LIMIT,
                                 mixed_normal_anomaly_groups_excluded=len(mixed),
                                 design_camera_counts=dict(Counter(v["camera"] for v, _ in pairs)),
                                 design_visible_area_counts=dict(Counter(_area_bin(v) for v, _ in pairs)),
                                 calibration_images=len(normals), calibration_target=CALIBRATION_LIMIT,
                                 calibration_camera_counts=dict(Counter(r["camera"] for r in normals)))
    if len(quick) < PAIR_LIMIT:
        remaining = [pair for pair in design if pair not in quick]
        quick.extend(remaining[:PAIR_LIMIT - len(quick)])

    # Round robin across classes, preferring disjoint workpieces before consuming repeats.
    design_groups = {r["group_id"] for pair in design for r in pair}
    manual_groups = set()
    for allow_overlap in (False, True):
        while len(manual) < 16:
            previous = len(manual)
            for category in ordered:
                candidates = [pair for pair in pools[category] if all(
                    r["group_id"] not in manual_groups and (allow_overlap or r["group_id"] not in design_groups)
                    for r in pair)]
                pick = _pick_pairs(candidates, 1, seed=seed, s0_groups=s0_groups, avoid=design_groups)
                if pick:
                    manual.extend(pick)
                    manual_groups.update(r["group_id"] for r in pick[0])
                if len(manual) == 16:
                    break
            if len(manual) == previous:
                break
    return design, quick, manual, calibration, details


def _member(archive, name, digest):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or name != path.as_posix():
        raise ValueError(f"unsafe archive member: {name}")
    payload = archive.read(name)
    if sha256(payload).hexdigest() != digest:
        raise ValueError(f"native member failed its audited hash: {name}")
    return payload


def _native_raster(payload, *, kind):
    raster = Image.open(BytesIO(payload))
    if (raster.format != kind or raster.size != NATIVE_SIZE or getattr(raster, "n_frames", 1) != 1
            or raster.getexif().get(274, 1) != 1):
        raster.close()
        raise ValueError(f"unexpected native {kind} geometry, orientation, or frame count")
    return raster


def _record_native(root, archive, row):
    key = fingerprint(row["view_id"])
    image_path = f"native/{key}.jpg"
    raw_image = _member(archive, row["image_member"], row["source_sha256"])
    with _native_raster(raw_image, kind="JPEG") as raster:
        rgb = raster.convert("RGB")
        digest = sha256(f"{rgb.width}x{rgb.height}\n".encode())
        digest.update(rgb.tobytes())
        if digest.hexdigest() != row["rgb_sha256"]:
            raise ValueError(f"decoded RGB changed since audit: {row['view_id']}")
    (root / image_path).write_bytes(raw_image)
    mask_path, mask = None, None
    if row["mask_member"] is not None:
        mask_path = f"native/{key}.png"
        raw_mask = _member(archive, row["mask_member"], row["mask_sha256"])
        with _native_raster(raw_mask, kind="PNG") as raster:
            if raster.mode not in {"1", "L"}:
                raise ValueError(f"unexpected native mask encoding: {row['view_id']}")
            mask = np.asarray(raster) > 0
        (root / mask_path).write_bytes(raw_mask)
    record = dict(row, native_image=image_path, native_mask=mask_path,
                  height=NATIVE_SIZE[1], width=NATIVE_SIZE[0], dataset_revision=REVISION)
    return record, mask


def _pair_records(pairs):
    for visible, normal in pairs:
        yield dict(pair_id="p-" + order_key(0, "pair-v1", visible["view_id"], normal["view_id"]),
                   category=visible["category"], camera=visible["camera"],
                   visible_view_id=visible["view_id"], normal_view_id=normal["view_id"],
                   visible_group_id=visible["group_id"], normal_group_id=normal["group_id"],
                   visible_area_bin=_area_bin(visible))


def _write_jsonl(root, name, records):
    with (root / name).open("x", encoding="utf-8") as out:
        for row in records:
            out.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def materialize(root, views, s0_groups, inputs, *, seed=SEED):
    design, quick, manual, calibration, details = select_cohorts(views, s0_groups, seed=seed)
    design_rows = [row for pair in design for row in pair]
    quick_rows = [row for pair in quick for row in pair]
    manual_rows = [row for pair in manual for row in pair]
    quick_ids = {r["view_id"] for r in quick_rows}
    design_groups = {r["group_id"] for r in design_rows}
    calibration_groups = {r["group_id"] for r in calibration}
    manual_groups = {r["group_id"] for r in manual_rows}
    for cohort, groups in ((design_rows, design_groups), (calibration, calibration_groups),
                           (manual_rows, manual_groups)):
        if len(groups) != len(cohort):
            raise ValueError("repeated physical groups within a cohort")
    if calibration_groups & (design_groups | s0_groups | manual_groups):
        raise ValueError("calibration overlaps the design role")
    mates = {x["view_id"]: y["view_id"] for pair in design for x, y in (pair, pair[::-1])}
    conflict_groups = _code_conflicts(views)
    design_ids = set(mates)
    needed = defaultdict(dict)
    for row in (*design_rows, *manual_rows, *calibration):
        needed[row["archive_path"]][row["view_id"]] = row
    (root / "native").mkdir()
    images, truth, ineligible = {}, {}, []
    for path, archive_rows in sorted(needed.items()):
        with ZipFile(path) as archive:
            ordered = sorted(archive_rows.values(), key=lambda r: archive.getinfo(r["image_member"]).header_offset)
            for row in ordered:
                view_id = row["view_id"]
                record, mask = _record_native(root, archive, row)
                record["overlaps_s0_design"] = row["group_id"] in s0_groups
                generated, missing, counts = labels(row, mask, conflicting_group=row["group_id"] in conflict_groups)
                record["quadrant_mask_pixels"] = counts
                record["area_bin"] = _area_bin(row) if row["visibility"] == "visible" else None
                images[view_id] = record
                if view_id in design_ids:
                    truth[view_id] = generated
                    ineligible.extend(dict(view_id=view_id, kind=kind, reason=reason)
                                      for kind, reason in sorted(missing.items()))

    questions = make_questions(truth, quick_ids, seed=seed)
    native = {view_id: row["native_image"] for view_id, row in images.items()}
    controls, control_gaps = make_controls(questions, mates, native, seed=seed)
    summaries = _letter_counts(questions, quick_ids)
    products = {
        "design_images.jsonl": _images(images, design_rows),
        "design_pairs.jsonl": _pair_records(design),
        "quick_images.jsonl": _images(images, quick_rows),
        "quick_pairs.jsonl": _pair_records(quick),
        "manual_pending.jsonl": _manual_records(images, manual_rows, design_groups, seed=seed),
        "manual_requests.jsonl": ({k: row[k] for k in ("annotation_id", "native_image")}
                                  for row in _manual_records(images, manual_rows, design_groups, seed=seed)),
        "calibration_images.jsonl": (dict(images[r["view_id"]], repeats=CALIBRATION_REPEATS) for r in calibration),
        "calibration_requests.jsonl": _calibration_requests(calibration, native),
        "questions.jsonl": questions,
        "question_gaps.jsonl": ineligible,
        "model_requests.jsonl": (model_request(q, native[q["view_id"]]) for q in questions),
        "controls.jsonl": controls,
        "control_requests.jsonl": (model_request(q, q["native_image"]) for q in controls),
        "control_gaps.jsonl": control_gaps,
    }
    for name, rows in products.items():
        _write_jsonl(root, name, rows)
    summary = dict(schema="realiad-automatic-questions-v1", dataset_revision=REVISION, seed=seed, inputs=inputs,
                   design_pairs=len(design), quick_pairs=len(quick), manual_items=len(manual_rows),
                   calibration_images=len(calibration), calibration_repeats=CALIBRATION_REPEATS,
                   targets=dict(design_pairs=96, quick_pairs=4, manual_items=32, calibration_images=240),
                   per_category=details, letter_counts=summaries,
                   question_counts=dict(Counter(q["kind"] for q in questions)),
                   question_gaps=dict(Counter(f"{q['kind']}:{q['reason']}" for q in ineligible)),
                   control_counts=dict(Counter(f"{q['variant']}:{q['kind']}" for q in controls)),
                   control_gaps=dict(Counter(f"{q['variant']}:{q['kind']}:{q['reason']}" for q in control_gaps)),
                   overlap_groups=dict(design_s0=sorted(design_groups & s0_groups),
                                       manual_s0=sorted(manual_groups & s0_groups),
                                       manual_design=sorted(manual_groups & design_groups),
                                       quick_design=sorted({r["group_id"] for r in quick_rows})),
                   manual_categories=len({r["category"] for r in manual_rows}),
                   manual_status="pending-blind-annotation", joint_metric_status="missing-structure-ground-truth",
                   code_sha256={Path(__file__).name: _digest(Path(__file__)),
                                "questions.py": _digest(Path(__file__).with_name("questions.py"))},
                   files={name: _digest(root / name) for name in products})
    (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                                       encoding="utf-8")
    return summary


def _code_conflicts(views):
    codes = defaultdict(set)
    conflicts = set()
    for row in views.values():
        if row["role"] == "design" and row["object_defect_code"] in DEFECT_LABELS:
            group = row["group_id"]
            codes[group].add(row["object_defect_code"])
            if row["official_view_code"] in DEFECT_LABELS:
                codes[group].add(row["official_view_code"])
            if row.get("filename_code") is not None:
                conflicts.add(group)
    return conflicts | {group for group, values in codes.items() if len(values) > 1}


def _images(images, rows):
    return (images[row["view_id"]] for row in rows)


def _manual_records(images, rows, design_groups, *, seed):
    items = []
    for row in rows:
        view = row["view_id"]
        items.append(dict(images[view], annotation_id="m-" + order_key(0, "manual-v1", view),
                          review_status="pending", reviewers_required=2,
                          overlaps_automatic_design=row["group_id"] in design_groups))
    return sorted(items, key=lambda r: order_key(seed, "manual-order", r["annotation_id"]))


def _calibration_requests(rows, native):
    for row in rows:
        view_id = row["view_id"]
        for repeat in range(1, CALIBRATION_REPEATS + 1):
            yield dict(question_id="c-" + order_key(0, "calibration-v1", view_id, repeat),
                       kind="binary", prompt=BINARY_PROMPT, native_image=native[view_id], repeat=repeat)


def _letter_counts(questions, quick_ids):
    result = {}
    for cohort, rows in (("design", questions), ("quick", [q for q in questions if q["view_id"] in quick_ids])):
        result[cohort] = {}
        for kind, options in OPTIONS.items():
            counts = Counter(q["answer"] for q in rows if q["kind"] == kind)
            counts = {chr(ord("A") + index): counts[chr(ord("A") + index)] for index in range(len(options))}
            if max(counts.values()) - min(counts.values()) > 1:
                raise ValueError(f"answer letters are imbalanced for {cohort}/{kind}")
            result[cohort][kind] = counts
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True, help="frozen catalog-design.jsonl")
    parser.add_argument("--calibration-catalog", type=Path, help="defaults to sibling catalog-calibration.jsonl")
    parser.add_argument("--s0-design", type=Path, help="defaults to sibling splits.json")
    parser.add_argument("--lock", type=Path, help="defaults to sibling lock.json")
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    args = parser.parse_args()
    calibration = args.calibration_catalog or args.catalog.with_name("catalog-calibration.jsonl")
    s0_design = args.s0_design or args.catalog.with_name("splits.json")
    lock_path = args.lock or args.catalog.with_name("lock.json")
    paths = [args.catalog, calibration, s0_design]
    lock = json.loads(lock_path.read_bytes())
    if lock["dataset_revision"] != REVISION or lock["seed"] != SEED:
        raise ValueError("expected the pinned Real-IAD release and seed 42 split")
    inputs = {str(path.resolve()): _digest(path) for path in paths}
    for path in paths:
        if inputs[str(path.resolve())] != lock["files"].get(path.name):
            raise ValueError(f"source file failed its dataset lock: {path}")
    inputs[str(lock_path.resolve())] = _digest(lock_path)
    views = _read_catalog([args.catalog, calibration])
    avoid = _s0_groups(s0_design, views)
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"a frozen output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".realiad-questions-", dir=output.parent) as tmp:
        staging = Path(tmp) / "cohort"
        staging.mkdir()
        summary = materialize(staging, views, avoid, inputs)
        staging.rename(output)
    print(json.dumps({k: summary[k] for k in ("design_pairs", "quick_pairs", "manual_items", "calibration_images")},
                     sort_keys=True))


if __name__ == "__main__":
    main()
