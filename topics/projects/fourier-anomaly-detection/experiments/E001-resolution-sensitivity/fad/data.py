"""Source-coordinate raster readers and frozen E001 manifest checks."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image


ROLES = ("ref", "ref2", "ref3", "cal", "dev", "confirm")
A2_DEVELOPMENT = frozenset({"sheet_metal", "fabric", "rice", "vial"})
A2_CONFIRMATION = frozenset({"can", "fruit_jelly", "wallplugs", "walnuts"})
REAL_CATEGORIES = frozenset({"bottle_cap", "mint", "usb_adaptor"})
DIGEST = re.compile(r"[0-9a-f]{64}")


def file_sha256(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rgb_sha256(image):
    digest = sha256(f"{image.width}x{image.height}\n".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def _check_raster(source, size, format_):
    if source.size != size or source.format != format_:
        raise ValueError(f"unexpected raster size/format {source.size} {source.format}, expected {size} {format_}")
    if getattr(source, "n_frames", 1) != 1 or source.getexif().get(274, 1) != 1:
        raise ValueError("raster is multi-frame or has non-identity EXIF orientation")


def decode_rgb(raw, size, format_):
    with Image.open(BytesIO(raw)) as source:
        _check_raster(source, size, format_)
        if source.mode not in {"RGB", "L"}:
            raise ValueError(f"unsupported image mode: {source.mode}")
        return source.convert("RGB"), source.mode


def decode_mask(raw, size, dataset):
    with Image.open(BytesIO(raw)) as source:
        _check_raster(source, size, "PNG")
        if source.mode not in {"1", "L"}:
            raise ValueError(f"unsupported mask mode: {source.mode}")
        histogram = source.histogram()
        if dataset == "a2" and not (
            sum(histogram[1:]) == histogram[1] or sum(histogram[1:]) == histogram[255]
        ):
            raise ValueError("A2 mask is not binary")
        return np.asarray(source) != 0, source.mode, histogram


def _read_raster_bytes(row, kind):
    path = Path(row[f"{kind}_path"])
    member = row[f"{kind}_member"]
    if member is None:
        return path.read_bytes()
    with ZipFile(path) as archive:
        return archive.read(member)


def load_rgb(row):
    """Read RGB without geometric or EXIF coordinate changes and check source identity."""
    raw = _read_raster_bytes(row, "image")
    if sha256(raw).hexdigest() != row["file_sha256"]:
        raise ValueError(f"image bytes changed: {row['id']}")
    format_ = {"a2": "PNG", "real": "JPEG"}[row["dataset"]]
    image, _ = decode_rgb(raw, (row["width"], row["height"]), format_)
    if rgb_sha256(image) != row["rgb_sha256"]:
        raise ValueError(f"decoded RGB changed: {row['id']}")
    return image


def load_mask(row):
    """Read a native H×W boolean mask, including empty masks for normal images."""
    size = (row["width"], row["height"])
    if row["label"] == 0:
        return np.zeros(size[::-1], dtype=bool)
    raw = _read_raster_bytes(row, "mask")
    if sha256(raw).hexdigest() != row["mask_sha256"]:
        raise ValueError(f"mask bytes changed: {row['id']}")
    mask, _, histogram = decode_mask(raw, size, row["dataset"])
    if sum(histogram[1:]) != row["mask_pixels"]:
        raise ValueError(f"foreground area changed: {row['id']}")
    return mask


def _valid_location(path, member, dataset):
    if not isinstance(path, str) or not Path(path).is_absolute():
        return False
    if dataset == "a2":
        return member is None and Path(path).suffix == ".png"
    if Path(path).suffix != ".zip" or not isinstance(member, str):
        return False
    archive_path = PurePosixPath(member)
    return (
        not archive_path.is_absolute() and archive_path.as_posix() == member
        and ".." not in archive_path.parts and "\\" not in member
    )


def _check_row(row):
    dataset, category, role = row["dataset"], row["category"], row["role"]
    label, width, height, area = row["label"], row["width"], row["height"], row["mask_pixels"]
    if dataset not in {"a2", "real"} or role not in ROLES or type(label) is not int or label not in (0, 1):
        raise ValueError("invalid dataset, role or label")
    if any(type(n) is not int or n <= 0 for n in (width, height)):
        raise ValueError("invalid raster dimensions")
    if type(area) is not int or not 0 <= area <= width * height or bool(area) != bool(label):
        raise ValueError("invalid foreground area")
    if type(row["tiny"]) is not bool or row["tiny"] != (0 < 400 * area < width * height):
        raise ValueError("invalid tiny flag")
    if role not in {"dev", "confirm"} and (label or row["lighting"] != "standard"):
        raise ValueError("reference or calibration has anomaly or nonstandard lighting")
    expected_pool = "train"
    if role in {"dev", "confirm"}:
        expected_pool = "test"
    elif role == "cal" and dataset == "a2":
        expected_pool = "validation"
    if row["official_pool"] != expected_pool:
        raise ValueError("role and official pool disagree")
    if dataset == "a2":
        expected_role = "dev" if category in A2_DEVELOPMENT else "confirm"
        if category not in A2_DEVELOPMENT | A2_CONFIRMATION or (
            role in {"dev", "confirm"} and role != expected_role
        ):
            raise ValueError("invalid A2 category or evaluation role")
    elif category not in REAL_CATEGORIES or row["camera"] != "C1" or row["lighting"] != "standard":
        raise ValueError("invalid Real-IAD category, camera or lighting")
    for key in ("id", "group", "lighting"):
        if not isinstance(row[key], str) or not row[key]:
            raise ValueError(f"invalid {key}")
    for key in ("file_sha256", "rgb_sha256", "rank_sha256"):
        if not isinstance(row[key], str) or not DIGEST.fullmatch(row[key]):
            raise ValueError(f"invalid {key}")
    if type(row["rank"]) is not int or row["rank"] < 1:
        raise ValueError("invalid group rank")
    if not _valid_location(row["image_path"], row["image_member"], dataset):
        raise ValueError("invalid image locator")
    if label:
        if not _valid_location(row["mask_path"], row["mask_member"], dataset):
            raise ValueError("invalid mask locator")
        if not isinstance(row["mask_sha256"], str) or not DIGEST.fullmatch(row["mask_sha256"]):
            raise ValueError("invalid mask digest")
    elif any(row[key] is not None for key in ("mask_path", "mask_member", "mask_sha256")):
        raise ValueError("normal image has a mask")


def validate_manifest(rows):
    """Check the complete manifest or a subset, with shared role and identity invariants."""
    if not rows:
        raise ValueError("empty manifest")
    ids, rasters, masks, groups = set(), set(), set(), {}
    supports = set()
    for index, row in enumerate(rows, start=1):
        try:
            _check_row(row)
            if row["id"] in ids:
                raise ValueError("duplicate image ID")
            ids.add(row["id"])
            group = row["group"]
            identity = tuple(row[key] for key in (
                "dataset", "category", "official_pool", "role", "label",
                "rank", "rank_sha256", "group_stratum",
            ))
            if groups.setdefault(group, identity) != identity:
                raise ValueError("group crosses roles or has inconsistent identity")
            for key in ("file_sha256", "rgb_sha256"):
                identity = (key, row[key])
                if identity in rasters:
                    raise ValueError(f"duplicate image {key}")
                rasters.add(identity)
            if row["mask_path"] is not None:
                mask = (row["mask_path"], row["mask_member"])
                if mask in masks:
                    raise ValueError("mask locator assigned twice")
                masks.add(mask)
            if row["role"] in {"ref", "ref2", "ref3"}:
                role = (row["dataset"], row["category"], row["role"])
                if role in supports:
                    raise ValueError("multiple references for one category and role")
                supports.add(role)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"manifest row {index}: {exc}") from exc


def read_manifest(path, expected_sha256=None):
    """Read UTF-8 JSONL, optionally enforce its frozen byte digest, and validate."""
    raw = Path(path).read_bytes()
    if expected_sha256 is not None and sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"manifest SHA-256 differs from frozen digest: {path}")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    validate_manifest(rows)
    return rows
