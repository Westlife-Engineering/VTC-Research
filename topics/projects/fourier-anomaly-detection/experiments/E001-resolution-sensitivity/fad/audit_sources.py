"""CPU source audit for the public A2 pools and ordinary Real-IAD 1024 partitions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
from zipfile import BadZipFile, ZipFile

from .data import decode_mask, decode_rgb, file_sha256, rgb_sha256


# arXiv:2503.21622v1, p. 6, Table IV: train, validation, public normal, public abnormal.
A2_INVENTORY = {
    "can": ((2232, 1024), (412, 46, 72, 90)),
    "fabric": ((2448, 2048), (387, 43, 66, 90)),
    "fruit_jelly": ((2100, 1520), (263, 37, 20, 60)),
    "rice": ((2448, 2048), (313, 35, 42, 90)),
    "sheet_metal": ((4224, 1056), (137, 19, 24, 90)),
    "vial": ((1400, 1900), (291, 41, 35, 105)),
    "wallplugs": ((2448, 2048), (293, 33, 60, 90)),
    "walnuts": ((2448, 2048), (432, 48, 60, 90)),
}
A2_LIGHT = re.compile(r"(\d{3})_(regular|overexposed|underexposed|shift_[1-4])\.png")
A2_PARTS = (("train", "good"), ("validation", "good"), ("test_public", "good"), ("test_public", "bad"))
REAL_REVISION = "6713deac4c5fb286c2139b2d674258a25af5ddde"
REAL_RELEASE_LOCK = "09e400b65c60055e16d3f5031f39cf4757369529959702de53b0b2c6aebdd8ef"
REAL_CODES = frozenset({"AK", "BX", "CH", "HS", "PS", "QS", "YW", "ZW"})
REAL_SAMPLE = re.compile(r"S(\d{4})")
REAL_CAMERAS = {f"C{i}" for i in range(1, 6)}
REAL_CATEGORIES_ORDERED = ("bottle_cap", "mint", "usb_adaptor")


def unique_keys(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("JSON contains duplicate keys")
    return values


def json_dump(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def jsonl_dump(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False), file=stream)


def _same_entries(expected, actual, location):
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    if missing or unexpected:
        raise ValueError(f"{location}: missing={missing} unexpected={unexpected}")


def _hash_rasters(row, read, size, format_):
    image = read(row["image_member"] or row["image_path"])
    decoded, mode = decode_rgb(image, size, format_)
    row.update(
        file_sha256=sha256(image).hexdigest(), rgb_sha256=rgb_sha256(decoded), image_mode=mode,
        image_bytes=len(image), width=size[0], height=size[1], mask_sha256=None, mask_mode=None,
        mask_bytes=0, mask_pixels=0, mask_levels=0, mask_pixels_at_least_128=0,
    )
    if row["mask_path"] is not None:
        payload = read(row["mask_member"] or row["mask_path"])
        _, mask_mode, histogram = decode_mask(payload, size, row["dataset"])
        row.update(
            mask_sha256=sha256(payload).hexdigest(), mask_mode=mask_mode, mask_bytes=len(payload),
            mask_pixels=sum(histogram[1:]), mask_levels=sum(value > 0 for value in histogram),
            mask_pixels_at_least_128=sum(histogram[128:]),
        )
    row["tiny"] = 0 < 400 * row["mask_pixels"] < size[0] * size[1]


def _audit_rows(rows, read, size, format_):
    for row in rows:
        try:
            _hash_rasters(row, read, size, format_)
        except (ValueError, OSError, KeyError, BadZipFile) as exc:
            row["audit_error"] = f"{type(exc).__name__}: {exc}"
        yield row


def _a2_pngs(directory):
    paths = sorted(directory.iterdir())
    if any(not p.is_file() or p.is_symlink() or p.suffix != ".png" for p in paths):
        raise ValueError(f"unexpected entry in {directory}")
    return paths


def audit_a2(root, output, category):
    size, expected = A2_INVENTORY[category]
    rows, counts = [], []
    seen_lights = defaultdict(set)
    for partition, state in A2_PARTS:
        official_pool = "test" if partition == "test_public" else partition
        images = _a2_pngs(root / category / partition / state)
        counts.append(len(images))
        masks = {}
        if state == "bad":
            directory = root / category / partition / "ground_truth" / state
            masks = {p.name: p for p in _a2_pngs(directory)}
            _same_entries({p.stem + "_mask.png" for p in images}, set(masks), directory)
        for image in images:
            match = A2_LIGHT.fullmatch(image.name)
            if match is None:
                raise ValueError(f"unrecognized A2 scene/light filename: {image}")
            scene, light = match.groups()
            if official_pool != "test" and light != "regular":
                raise ValueError(f"nonregular light in A2 {partition}: {image}")
            group = f"a2/{category}/{partition}/{state}/{scene}"
            seen_lights[group].add(light)
            relative = image.relative_to(root).as_posix()
            mask = masks.get(image.stem + "_mask.png")
            rows.append(dict(
                id=f"a2/{relative}", dataset="a2", category=category, group=group,
                official_pool=official_pool, official_partition=partition,
                canonical_path=relative, scene=scene, camera=None, source_lighting=light,
                lighting="standard" if light == "regular" else light, label=int(state == "bad"),
                image_path=str(image), image_member=None, mask_path=str(mask) if mask else None,
                mask_member=None, mask_relative_path=mask.relative_to(root).as_posix() if mask else None,
            ))
    if tuple(counts) != expected:
        raise ValueError(f"{category}: observed A2 counts {counts} differ from v1 Table IV {expected}")
    if any("regular" not in lights for lights in seen_lights.values()):
        raise ValueError(f"{category}: missing regular image within A2 group")
    audit = output / f"a2-{category}.jsonl"
    jsonl_dump(audit, _audit_rows(rows, lambda path: Path(path).read_bytes(), size, "PNG"))
    return dict(dataset="a2", category=category, rows=len(rows), groups=len(seen_lights), counts=counts)


def _release_entry(path, name, expected):
    digest, size = expected[name]
    if path.stat().st_size != size or file_sha256(path) != digest:
        raise ValueError(f"size or SHA-256 differs from official LFS lock: {path}")
    return dict(path=str(path), sha256=digest, bytes=size)


def release_entries(root):
    lock = (root / ".download" / "manifest.tsv").read_bytes()
    if sha256(lock).hexdigest() != REAL_RELEASE_LOCK:
        raise ValueError("unexpected Real-IAD official release manifest SHA-256")
    entries = {}
    for line in lock.decode("utf-8").splitlines():
        digest, size, name = line.split("\t")
        entries[name] = (digest, int(size))
    return entries


def real_annotations(payload, category, archive_path):
    document = json.loads(payload, object_pairs_hook=unique_keys)
    if set(document) != {"meta", "train", "test"} or document["meta"] != {
        "prefix": category + "/", "normal_class": "OK", "pre_transform": False,
    }:
        raise ValueError(f"unexpected ordinary Real-IAD JSON schema: {category}")

    cameras = re.compile(
        rf"{re.escape(category)}_+(\d{{4}})_(OK|NG_([A-Z]{{2}}))_(C[1-5])_(\d{{14}})\.jpg"
    )
    rows, groups, masks = {}, defaultdict(list), set()
    for pool in ("train", "test"):
        for entry in document[pool]:
            relative = entry["image_path"]
            path = PurePosixPath(relative)
            normal = len(path.parts) == 3 and path.parts[0] == "OK"
            abnormal = len(path.parts) == 4 and path.parts[0] == "NG" and path.parts[1] in REAL_CODES
            if not (normal or abnormal) or relative != path.as_posix() or entry["category"] != category:
                raise ValueError(f"unexpected Real-IAD category or path: {entry}")
            sample = REAL_SAMPLE.fullmatch(path.parent.name)
            camera = cameras.fullmatch(path.name)
            if sample is None or camera is None or sample[1] != camera[1]:
                raise ValueError(f"invalid Real-IAD sample/camera identity: {relative}")
            _, status, defect, view, timestamp = camera.groups()
            object_code = "OK" if normal else path.parts[1]
            view_code = entry["anomaly_class"]
            mask = entry["mask_path"]
            if (normal and (status != "OK" or view_code != "OK" or mask is not None)) or (
                abnormal and (defect != object_code or view_code not in {object_code, "OK"})
            ) or (mask is None) != (view_code == "OK") or (
                mask is not None and mask != path.with_suffix(".png").as_posix()
            ):
                raise ValueError(f"Real-IAD object, view label or mask mismatch: {entry}")
            group = f"real/{category}/{path.parent.as_posix()}"
            member = f"{category}/{relative}"
            mask_member = f"{category}/{mask}" if mask else None
            if member in rows or mask_member in masks:
                raise ValueError(f"duplicate Real-IAD image or mask assignment: {member}")
            row = dict(
                id=f"real/{member}", dataset="real", category=category, group=group, official_pool=pool,
                canonical_path=member, camera=view, capture_timestamp=timestamp, object_code=object_code,
                view_code=view_code, lighting="standard", label=int(view_code != "OK"),
                image_path=str(archive_path), image_member=member,
                mask_path=str(archive_path) if mask_member else None, mask_member=mask_member,
            )
            rows[member] = row
            groups[group].append(row)
            if mask_member:
                masks.add(mask_member)
    for group, siblings in groups.items():
        if (
            len(siblings) != 5 or {r["camera"] for r in siblings} != REAL_CAMERAS
            or len({r["capture_timestamp"] for r in siblings}) != 1
            or len({r["official_pool"] for r in siblings}) != 1
        ):
            raise ValueError(f"group violates five-camera, capture-time or partition rules: {group}")
    return rows, masks, len(groups)


def audit_real(root, output, category, entries):
    archive_name = f"realiad_1024/{category}.zip"
    archive_path = root / archive_name
    archive_record = _release_entry(archive_path, archive_name, entries)
    with ZipFile(root / "realiad_jsons.zip") as index:
        index_member = f"realiad_jsons/{category}.json"
        payload = index.read(index_member)
    rows, masks, groups = real_annotations(payload, category, archive_path)
    with ZipFile(archive_path) as archive:
        infos = archive.infolist()
        if len(infos) != len({i.filename for i in infos}):
            raise ValueError(f"duplicate ZIP entries in {archive_path}")
        _same_entries(rows.keys() | masks, {i.filename for i in infos if not i.is_dir()}, archive_path)
        # Read in physical order to avoid needless seeks on the shared filesystem.
        ordered = (rows[i.filename] for i in sorted(infos, key=lambda i: i.header_offset) if i.filename in rows)
        jsonl_dump(output / f"real-{category}.jsonl", _audit_rows(ordered, archive.read, (1024, 1024), "JPEG"))
    return dict(
        dataset="real", category=category, rows=len(rows), groups=groups, masks=len(masks),
        counts=dict(Counter(r["official_pool"] for r in rows.values())), archive=archive_record,
        index_member=index_member, index_member_sha256=sha256(payload).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=3)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("set CUDA_VISIBLE_DEVICES='' for CPU execution")
    args.output.mkdir()
    a2_root = (args.assets / "MVTec-AD-2").resolve(strict=True)
    real_root = (args.assets / "Real-IAD").resolve(strict=True)
    entries = release_entries(real_root)
    index_name = "realiad_jsons.zip"
    index_record = _release_entry(real_root / index_name, index_name, entries)
    metadata = {}
    for name in ("SOURCE.txt", "readme.txt", "license.txt"):
        path = a2_root / name
        metadata[name] = dict(path=str(path), sha256=file_sha256(path), bytes=path.stat().st_size)
    metadata["SOURCE.txt"]["receipt"] = (a2_root / "SOURCE.txt").read_text()
    summaries, errors = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = {
            pool.submit(audit_a2, a2_root, args.output, category): ("a2", category)
            for category in A2_INVENTORY
        }
        for category in REAL_CATEGORIES_ORDERED:
            tasks[pool.submit(audit_real, real_root, args.output, category, entries)] = ("real", category)
        for task in as_completed(tasks):
            try:
                summary = task.result()
            except (ValueError, OSError, KeyError, BadZipFile) as exc:
                errors.append(dict(dataset=tasks[task][0], category=tasks[task][1], error=str(exc)))
                print(f"failed {tasks[task]}: {exc}", flush=True)
            else:
                summaries.append(summary)
                print(f"audited {summary['dataset']}/{summary['category']}: {summary['rows']} images", flush=True)
    for summary in summaries:
        path = args.output / f"{summary['dataset']}-{summary['category']}.jsonl"
        summary["row_audit_sha256"] = file_sha256(path)
    json_dump(args.output / "sources.json", dict(
        a2=dict(official_source="https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2",
                official_table="https://arxiv.org/html/2503.21622v1#S3.T4", local_release=metadata),
        real=dict(revision=REAL_REVISION, download_manifest_sha256=REAL_RELEASE_LOCK, index=index_record,
                  official_source=f"https://huggingface.co/datasets/Real-IAD/Real-IAD/tree/{REAL_REVISION}"),
        categories=sorted(summaries, key=lambda s: (s["dataset"], s["category"])), errors=errors,
    ))
    if errors:
        raise SystemExit("source enumeration failed; see sources.json")


if __name__ == "__main__":
    main()
