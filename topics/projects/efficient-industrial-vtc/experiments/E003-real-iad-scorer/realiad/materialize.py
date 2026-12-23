"""Retrieve requested IDs and exact original files from a digest-locked Real-IAD catalog."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from zipfile import ZipFile

from s0.manifest import ELIGIBLE, ROLES
from s0.records import read_json, sha_file

from .freeze import copy_native


def locked_rows(data: Path, lock_sha256: str, selected: dict[str, str]):
    lock = read_json(data / "lock.json", lock_sha256)
    chosen_roles = set(selected.values())
    files = lock["files"]
    role_catalogs = {f"catalog-{role}.jsonl" for role in chosen_roles}
    catalogs = sorted(role_catalogs) if role_catalogs <= files.keys() else ["catalog.jsonl"]
    if lock["schema"] != "realiad-s0-data-v1" or not chosen_roles:
        raise ValueError("frozen Real-IAD catalog failed its checksum")
    matched = {}
    for name in catalogs:
        catalog = data / name
        if sha_file(catalog) != files[name]:
            raise ValueError(f"frozen Real-IAD catalog failed its checksum: {catalog}")
        with catalog.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = row["view_id"]
                role = selected.get(key)
                if role is not None:
                    if row["role"] != role or row["visibility"] not in ELIGIBLE:
                        raise ValueError(f"{key} is outside {role} or has an excluded label")
                    matched[key] = row
    if missing := selected.keys() - matched.keys():
        raise ValueError(f"view IDs absent from frozen catalog: {sorted(missing)}")
    return matched


def originals(rows, output: Path):
    by_archive = defaultdict(list)
    for row in rows.values():
        by_archive[row["archive_path"]].append(row)
    paths = {}
    for archive_path, bucket in by_archive.items():
        with ZipFile(archive_path) as archive:
            for row in bucket:
                paths[row["view_id"]] = copy_native(output, row, archive)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--lock-sha256", required=True)
    parser.add_argument("--role", required=True, choices=sorted(ROLES))
    parser.add_argument("--view-id", action="append", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if len(args.view_id) != len(set(args.view_id)):
        raise ValueError("requested view IDs must be unique")
    destination = args.output.resolve()
    lock = read_json(args.data / "lock.json", args.lock_sha256)
    source = Path(lock["dataset_root"])
    if source == destination or source in destination.parents:
        raise ValueError("destination must be outside the read-only archive root")
    views = locked_rows(args.data, args.lock_sha256, dict.fromkeys(args.view_id, args.role))
    for key, (image, mask) in originals(views, destination).items():
        print(json.dumps({"view_id": key, "image": str(image), "mask": str(mask) if mask else None}))


if __name__ == "__main__":
    main()
