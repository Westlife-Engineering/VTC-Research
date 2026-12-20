"""Reconcile the official release index and fingerprint every original raster on CPU."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

from PIL import Image, UnidentifiedImageError

from s0.manifest import DATASET_REVISION, is_digest


MANIFEST_SHA256 = "09e400b65c60055e16d3f5031f39cf4757369529959702de53b0b2c6aebdd8ef"
CAMERAS = {f"C{i}" for i in range(1, 6)}
CAMERA = re.compile(r"_(C[1-5])_(\d{14})\.jpg$")
FILENAME_CODE = re.compile(r"_NG_([A-Z]{2})_C[1-5]_")
SAMPLE = re.compile(r"S\d+")
CODES = frozenset({"AK", "BX", "CH", "HS", "PS", "QS", "YW", "ZW"})
NATIVE_SIZE = (1024, 1024)
MASK_POLICY = "Real-IAD 1024 grayscale PNG; nonzero is foreground"


def canonical(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def unique_keys(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("duplicate keys in release JSON")
    return values


def release_archives(root):
    manifest = (root / ".download" / "manifest.tsv").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST_SHA256:
        raise ValueError("unexpected download manifest for the pinned release")
    entries = {}
    for line in manifest.decode().splitlines():
        digest, size, name = line.split("\t")
        path = PurePosixPath(name)
        expected_name = name == "realiad_jsons.zip" or (
            len(path.parts) == 2 and path.parts[0] == "realiad_1024" and path.suffix == ".zip"
        )
        if not is_digest(digest) or not expected_name or name in entries:
            raise ValueError(f"invalid release archive manifest entry: {name}")
        if (root / name).stat().st_size != int(size):
            raise ValueError(f"release archive size differs from lock: {name}")
        entries[name] = {"sha256": digest, "bytes": int(size)}
    if len(entries) != 31 or "realiad_jsons.zip" not in entries:
        raise ValueError("pinned Real-IAD release requires 30 categories and its official index")
    return entries


def annotations(payload, category):
    data = json.loads(payload, object_pairs_hook=unique_keys)
    meta = data["meta"]
    if set(data) != {"meta", "train", "test"} or meta != {
        "prefix": category + "/", "normal_class": "OK", "pre_transform": False,
    }:
        raise ValueError(f"unexpected full-release JSON schema: {category}")

    views, objects, masks = {}, defaultdict(list), set()
    for split in ("train", "test"):
        for item in data[split]:
            local_image, local_mask = item["image_path"], item["mask_path"]
            parts = PurePosixPath(local_image).parts
            normal_object = len(parts) == 3 and parts[0] == "OK"
            anomaly_object = len(parts) == 4 and parts[0] == "NG" and parts[1] in CODES
            camera = CAMERA.search(local_image)
            if (
                item["category"] != category or not (normal_object or anomaly_object)
                or not SAMPLE.fullmatch(parts[-2]) or camera is None
                or "/".join(parts) != local_image
            ):
                raise ValueError(f"unsupported sample, category, or camera path: {local_image}")
            code = parts[1] if anomaly_object else "OK"
            label = item["anomaly_class"]
            filename_code = FILENAME_CODE.search(parts[-1]) if anomaly_object else None
            if (
                (local_mask is None and label != "OK")
                or (local_mask is not None and (
                    filename_code is None or label not in CODES or label != filename_code[1]
                    or local_mask != local_image[:-4] + ".png"
                ))
            ):
                raise ValueError(f"view label and paired mask annotation disagree: {local_image}")
            image = meta["prefix"] + local_image
            mask = None if local_mask is None else meta["prefix"] + local_mask
            if image in views or (mask is not None and mask in masks):
                raise ValueError(f"duplicate image or mask association: {image}")
            object_id = str(PurePosixPath(image).parent)
            view = dict(
                view_id=image, object_id=object_id, category=category, image_member=image, mask_member=mask,
                camera=camera[1], capture_timestamp=camera[2], official_split=split,
                object_defect_code=code, official_view_code=label,
            )
            if filename_code is not None and filename_code[1] != code:
                view["filename_code"] = filename_code[1]
            objects[object_id].append(view)
            views[image] = view
            if mask is not None:
                masks.add(mask)

    for object_id, siblings in objects.items():
        if (
            len(siblings) != 5 or {view["camera"] for view in siblings} != CAMERAS
            or len({view["official_split"] for view in siblings}) != 1
        ):
            raise ValueError(f"official sample directory fails the five-camera check: {object_id}")
    return views, masks


def inspect_image(raw):
    with Image.open(BytesIO(raw)) as source:
        if source.format != "JPEG" or source.size != NATIVE_SIZE:
            raise ValueError(f"image format or dimensions {source.format} {source.size}")
        if getattr(source, "n_frames", 1) != 1 or source.getexif().get(274, 1) != 1:
            raise ValueError("image is multi-frame or has a non-identity EXIF orientation")
        rgb = source if source.mode == "RGB" else source.convert("RGB")
        digest = sha256(f"{rgb.width}x{rgb.height}\n".encode())
        digest.update(rgb.tobytes())
        return digest.hexdigest(), source.mode


def inspect_mask(raw):
    with Image.open(BytesIO(raw)) as source:
        if source.format != "PNG" or source.size != NATIVE_SIZE or source.mode not in {"1", "L"}:
            raise ValueError(f"mask format, dimensions or mode {source.format} {source.size} {source.mode}")
        if getattr(source, "n_frames", 1) != 1 or source.getexif().get(274, 1) != 1:
            raise ValueError("mask is multi-frame or has a non-identity EXIF orientation")
        histogram = source.histogram()
        levels = tuple(i for i, count in enumerate(histogram) if count)
        binary = set(levels) <= {0, 1} or set(levels) <= {0, 255}
        return dict(
            mask_pixels=sum(histogram[1:]), mask_pixels_at_least_128=sum(histogram[128:]),
            mask_mode=source.mode, mask_levels=len(levels), mask_encoding="binary" if binary else "grayscale",
        )


def audit_rasters(view, archive):
    raw = archive.read(view["image_member"])
    view.update(source_sha256=sha256(raw).hexdigest(), rgb_sha256=None, image_mode=None)
    errors = []
    try:
        view["rgb_sha256"], view["image_mode"] = inspect_image(raw)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        errors.append(f"invalid JPEG raster: {exc}")

    view.update(mask_sha256=None, mask_mode=None, mask_levels=None, mask_encoding=None,
                mask_pixels=None, mask_pixels_at_least_128=None)
    if view["mask_member"] is not None:
        raw_mask = archive.read(view["mask_member"])
        view["mask_sha256"] = sha256(raw_mask).hexdigest()
        try:
            view.update(inspect_mask(raw_mask))
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            errors.append(f"invalid aligned PNG raster: {exc}")
        if view["mask_pixels"] == 0:
            errors.append("official anomaly label with empty mask")
    if errors:
        view.update(visibility="excluded", visibility_evidence="; ".join(errors))
    elif view["mask_pixels"]:
        view.update(visibility="visible", visibility_evidence="official same-view mask with positive pixels")
    elif view["object_defect_code"] == "OK":
        view.update(visibility="normal", visibility_evidence="official OK view in OK sample directory")
    else:
        view.update(
            visibility="invisible",
            visibility_evidence="official OK view with null mask and no PNG in abnormal sample directory",
        )


def audit_archive(root, output, archive_name, identity, index_identity):
    category = PurePosixPath(archive_name).stem
    entry_name = f"realiad_jsons/{category}.json"
    with ZipFile(root / "realiad_jsons.zip") as index:
        payload = index.read(entry_name)
    views, masks = annotations(payload, category)
    result = output / f"{category}.jsonl"
    partial = output / f"{category}.partial"
    with ZipFile(root / archive_name) as archive, partial.open("x") as stream:
        infos = archive.infolist()
        members = {info.filename for info in infos if not info.is_dir()}
        expected = views.keys() | masks
        if len({item.filename for item in infos}) != len(infos) or members != expected:
            raise ValueError(
                f"{archive_name}: duplicate members or archive/JSON differences "
                f"({len(expected - members)} missing, {len(members - expected)} unindexed)"
            )
        stream.write(canonical(dict(
            dataset_revision=DATASET_REVISION, archive=archive_name, archive_identity=identity,
            index_member=entry_name, index_member_sha256=sha256(payload).hexdigest(),
            index_identity=index_identity, mask_policy=MASK_POLICY,
        )))
        for member in infos:
            view = views.get(member.filename)
            if view is not None:
                audit_rasters(view, archive)
                stream.write(canonical(view))
    partial.rename(result)
    return category, len(views), len(masks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--category", action="append", help="Audit only this named archive; repeat as needed.")
    arguments = parser.parse_args()
    root, output = arguments.dataset_root.resolve(strict=True), arguments.output.resolve()
    archives = release_archives(root)
    output.mkdir(parents=True, exist_ok=True)
    if not arguments.category and any(output.iterdir()):
        raise ValueError(f"audit output directory must be empty: {output}")
    index = archives.pop("realiad_jsons.zip")
    if arguments.category:
        available = {PurePosixPath(name).stem: name for name in archives}
        archives = {available[category]: archives[available[category]] for category in arguments.category}
    for name in archives:
        category = PurePosixPath(name).stem
        if any((output / f"{category}{suffix}").exists() for suffix in (".partial", ".jsonl")):
            raise ValueError(f"audit destination exists for {category}")
    errors = []
    with ProcessPoolExecutor(max_workers=arguments.workers) as pool:
        tasks = {pool.submit(audit_archive, root, output, name, identity, index): name
                 for name, identity in archives.items()}
        for done in as_completed(tasks):
            try:
                category, images, masks = done.result()
                print(f"{category} {images} JPEGs {masks} PNGs", flush=True)
            except (ValueError, OSError) as exc:
                failed = tasks[done]
                errors.append(failed)
                print(f"FAILED {failed}: {exc}", flush=True)
    if errors:
        raise ValueError(f"archive audit failed for {errors}")


if __name__ == "__main__":
    main()
