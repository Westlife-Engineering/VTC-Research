"""Resolve traceable earlier Real-IAD usage at the image and physical-object levels."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import PurePosixPath

from .data import REAL_CATEGORIES


S0_CATALOG_SHA256 = "f99d73e3b2cce6613627473c97d7a2068556b41db986c99571e7e56f773c40da"
E010_RUN = "20261222T204706Z-gpu41-2b657daedbbb4396ac3d7a0854fa861b"


def _image_group(member):
    return f"real/{PurePosixPath(member).parent.as_posix()}"


class Exposure:
    def __init__(self):
        self.images = defaultdict(set)
        self.groups = defaultdict(set)
        self.evidence = []
        self.integrity_catalog = {}

    def _add(self, source, member, source_sha=None, rgb_sha=None):
        if not member or member.split("/", 1)[0] not in REAL_CATEGORIES:
            return False
        self.images[("path", member)].add(source)
        if source_sha:
            self.images[("file", source_sha)].add(source)
        if rgb_sha:
            self.images[("rgb", rgb_sha)].add(source)
        self.groups[_image_group(member)].add(source)
        return True

    def _source(self, path, kind, expected=None):
        if not path.is_file():
            self.evidence.append(dict(kind=kind, path=str(path), status="missing"))
            return None, None
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        if expected is not None and digest != expected:
            self.evidence.append(dict(kind=kind, path=str(path), sha256=digest, status="hash_mismatch"))
            return None, None
        summary = dict(kind=kind, path=str(path), sha256=digest, status="matched_against")
        self.evidence.append(summary)
        return raw, summary

    def _row(self, source, row):
        member = row.get("image_member") or row.get("view_id")
        return self._add(source, member, row.get("source_sha256"), row.get("rgb_sha256"))

    def _s0(self, root):
        raw, receipt = self._source(root / "data/catalog.jsonl", "E003 source audit catalog", S0_CATALOG_SHA256)
        if raw is not None:
            for line in raw.splitlines():
                row = json.loads(line)
                if row["category"] in REAL_CATEGORIES:
                    self.integrity_catalog[row["image_member"]] = row
            receipt["in_scope_images"] = len(self.integrity_catalog)
        raw, receipt = self._source(root / "data/splits.json", "E003 smoke/train/design input lists")
        if raw is not None:
            receipt["in_scope_images"] = sum(
                self._row(f"efficient-industrial/E003/{role}", self.integrity_catalog.get(member, {"view_id": member}))
                for role, members in json.loads(raw).items()
                for member in members
            )

    def _bank(self, root):
        for category in sorted(REAL_CATEGORIES):
            raw, receipt = self._source(root / category / "bank.json", "E001 Real-IAD normal feature bank")
            if raw is None:
                continue
            bank = json.loads(raw)
            receipt["in_scope_images"] = sum(
                self._row(f"efficient-industrial/E001/{role}", row)
                for role in ("references", "calibration") for row in bank[role]
            )

    def _qa(self, root):
        for phase, keys in (
            ("real-design", ("calibration_images", "design_images", "quick_images")),
            ("real-review", ("design_images",)),
        ):
            for key in keys:
                raw, receipt = self._source(root / phase / f"{key}.jsonl", f"E002 {phase}/{key} input list")
                if raw is not None:
                    receipt["in_scope_images"] = sum(
                        self._row(f"efficient-industrial/E002/{phase}/{key}", json.loads(line))
                        for line in raw.splitlines()
                    )

    def _e010(self, root):
        raw, receipt = self._source(root / "inputs.json", "Fourier E010 scored input list")
        if raw is not None:
            receipt["in_scope_images"] = sum(
                self._add("fourier-backbone/E010/scored", row["image_path"].split("::", 1)[1], row["sha256"])
                for row in json.loads(raw)
                if row["dataset"] == "Real-IAD" and row["category"] in REAL_CATEGORIES
            )

    @classmethod
    def read(cls, runs):
        exposure = cls()
        if runs is None:
            return exposure
        industrial = runs / "efficient-industrial-vtc"
        exposure._s0(industrial / "E003/real-s0")
        exposure._bank(industrial / "E001/realbank/v1")
        exposure._qa(industrial / "E002")
        exposure._e010(runs / "fourier-industrial-ad/E010" / E010_RUN)
        return exposure

    def annotate(self, row):
        image_sources = set()
        for kind, value in (("path", row["canonical_path"]), ("file", row["file_sha256"]), ("rgb", row["rgb_sha256"])):
            image_sources.update(self.images.get((kind, value), ()))
        group_sources = image_sources | self.groups.get(row["group"], set())
        if image_sources:
            status = "seen_exact_image"
        elif group_sources:
            status = "seen_other_view"
        else:
            status = "unknown"
        historical = self.integrity_catalog.get(row["canonical_path"]) if row["dataset"] == "real" else None
        if historical is not None and (
            historical["source_sha256"] != row["file_sha256"]
            or historical["rgb_sha256"] != row["rgb_sha256"]
            or historical["mask_sha256"] != row["mask_sha256"]
            or historical["official_split"] != row["official_pool"]
        ):
            raise ValueError(f"earlier source audit disagrees on original input: {row['id']}")
        row.update(
            historical_exposure=status, historical_image_sources=sorted(image_sources),
            historical_group_sources=sorted(group_sources), historical_integrity_audit=historical is not None,
        )
