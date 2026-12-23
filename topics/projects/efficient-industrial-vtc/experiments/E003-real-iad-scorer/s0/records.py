"""Digest-locked original-file manifests and immutable training feature archives."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from safetensors.torch import load, save

from .capture import CachedView, TRAIN_GRID, load_original_rgb
from .geometry import MODEL_REVISION
from .manifest import DATASET_REVISION, Manifest, View, is_digest


REAL = "real-iad-1024"
FIXTURE = "cpu-unit-fixture"


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(data) -> bytes:
    return (json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode()


def _pairs(pairs):
    output = dict(pairs)
    if len(output) != len(pairs):
        raise ValueError("duplicate keys in frozen JSON")
    return output


def read_locked(path: Path, expected: str) -> bytes:
    if not is_digest(expected):
        raise ValueError("a frozen SHA-256 is required")
    data = path.read_bytes()
    if sha_bytes(data) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return data


def read_json(path: Path, expected: str | None = None):
    raw = path.read_bytes() if expected is None else read_locked(path, expected)
    return json.loads(raw, object_pairs_hook=_pairs)


def atomic_bytes(path: Path, data: bytes, *, replace: bool = False):
    """Publish one complete file, with exclusive creation for immutable records."""
    with NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as output:
        temp = Path(output.name)
        try:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
            if replace:
                os.replace(temp, path)
            else:
                os.link(temp, path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temp.unlink(missing_ok=True)


def code_fingerprint() -> str:
    here = Path(__file__).parent
    return sha_bytes(canonical({file.name: sha_file(file) for file in sorted(here.glob("*.py"))}))


def _inside(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError("source paths must be nonempty and relative to the original dataset root")
    path = (root / relative).resolve(strict=True)
    if not path.is_file() or root not in path.parents:
        raise ValueError(f"source path escapes the original dataset root: {relative!r}")
    return path


@dataclass(frozen=True)
class Sources:
    manifest: Manifest
    paths: dict[str, tuple[str, str | None]]
    root: Path
    sha256: str
    kind: str

    def image(self, view_id: str, role: str) -> Path:
        view = self.manifest.require(view_id, role)
        path = _inside(self.root, self.paths[view_id][0])
        if view.rgb_sha256 is not None:
            load_original_rgb(path, view)
        elif sha_file(path) != view.source_sha256:
            raise ValueError(f"original image hash mismatch: {view_id!r}")
        return path

    def originals(self, view_id: str, role: str) -> tuple[Path, Path | None]:
        image = self.image(view_id, role)
        view = self.manifest.require(view_id, role)
        mask_path = self.paths[view_id][1]
        mask = _inside(self.root, mask_path) if mask_path is not None else None
        if (mask is None) != (view.mask_sha256 is None) or (
            mask is not None and sha_file(mask) != view.mask_sha256
        ):
            raise ValueError(f"original mask hash mismatch: {view_id!r}")
        return image, mask


def real_sources(path: Path, sha256: str, root: Path) -> Sources:
    raw = read_json(path, sha256)
    if set(raw) != {
        "schema", "kind", "dataset_revision", "model_revision", "release_evidence",
        "training_categories", "held_out", "views",
    } or (
        raw["schema"] != "e003-sources-v1"
        or raw["kind"] != REAL
        or raw["dataset_revision"] != DATASET_REVISION
        or raw["model_revision"] != MODEL_REVISION
        or not isinstance(raw["release_evidence"], str)
        or not raw["release_evidence"].strip()
        or len(raw["training_categories"]) != 24
        or len(raw["held_out"]) != 6
    ):
        raise ValueError("frozen original Real-IAD 1024 manifest with 24/6 categories required")
    views, paths = [], {}
    for item in raw["views"]:
        record = dict(item)
        image = record.pop("image")
        mask = record.pop("mask")
        record["related_ids"] = tuple(record.get("related_ids", ()))
        view = View(**record)
        if view.visibility != "excluded" and view.rgb_sha256 is None:
            raise ValueError(f"reviewed decoded RGB fingerprint missing: {view.view_id!r}")
        if (mask is None) != (view.mask_sha256 is None):
            raise ValueError(f"mask path and identity disagree: {view.view_id!r}")
        views.append(view)
        paths[view.view_id] = image, mask
    manifest = Manifest(
        views, dataset_revision=raw["dataset_revision"], training_categories=raw["training_categories"],
        held_out=raw["held_out"],
    )
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("original dataset root must be a directory")
    return Sources(manifest, paths, root, sha256, REAL)


def _archive_header(sources: Sources, host_sha256: str):
    if not is_digest(host_sha256):
        raise ValueError("cache requires the locked host provenance hash")
    return dict(
        schema="e003-cache-v1", kind=sources.kind, source_sha256=sources.sha256, role="train",
        model_revision=MODEL_REVISION, dataset_revision=DATASET_REVISION,
        host_sha256=host_sha256, grid=[TRAIN_GRID.h, TRAIN_GRID.w], code=code_fingerprint(),
    )


def _feature_name(view_id: str) -> str:
    return sha_bytes(view_id.encode()) + ".safetensors"


def save_archive(
    root: Path, sources: Sources, keys: tuple[str, ...], *, host_sha256: str, capture,
) -> str:
    """Write a complete archive once. Absence of the final lock marks an incomplete attempt."""
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("archive IDs must be unique and nonempty")
    header = _archive_header(sources, host_sha256)
    for key in keys:
        sources.manifest.require(key, "train")
    root.mkdir(parents=True, exist_ok=False)
    entries = {}
    for key in keys:
        image, mask = sources.originals(key, "train")
        record = capture(key, image, mask)
        record.validate(sources.manifest.require(key, "train"), TRAIN_GRID)
        tensors = save({"rows": record.rows.contiguous(), "coverage": record.coverage.contiguous()})
        atomic_bytes(root / _feature_name(key), tensors)
        entries[key] = sha_bytes(tensors)
    lock = canonical(dict(**header, entries=entries))
    atomic_bytes(root / "cache-lock.json", lock)
    return sha_bytes(lock)


class Archive:
    def __init__(self, root: Path, sources: Sources, cache_sha256: str, *, fixture=False):
        lock = read_json(root / "cache-lock.json", cache_sha256)
        entries = lock.pop("entries", {})
        expected_kind = FIXTURE if fixture else REAL
        if (
            sources.kind != expected_kind
            or lock != _archive_header(sources, lock.get("host_sha256"))
            or not entries
            or not all(is_digest(value) for value in entries.values())
        ):
            raise ValueError("archive does not match the task, real/fixture class, or frozen code")
        for key in entries:
            sources.manifest.require(key, "train")
        self.root, self.sources, self.entries = root, sources, entries
        self.sha256, self.host_sha256 = cache_sha256, lock["host_sha256"]

    def verify_originals(self, keys: tuple[str, ...]):
        for key in keys:
            if key not in self.entries:
                raise ValueError(f"required training view missing from archive: {key!r}")
            self.sources.originals(key, "train")

    def __call__(self, key: str) -> CachedView:
        view = self.sources.manifest.require(key, "train")
        if key not in self.entries:
            raise ValueError(f"view missing from cache: {key!r}")
        payload = read_locked(self.root / _feature_name(key), self.entries[key])
        tensors = load(payload)
        if set(tensors) != {"rows", "coverage"}:
            raise ValueError("unexpected tensors in S0 cache")
        return CachedView(
            key, view.source_sha256, view.mask_sha256, MODEL_REVISION, DATASET_REVISION, TRAIN_GRID,
            tensors["rows"], tensors["coverage"],
        )
