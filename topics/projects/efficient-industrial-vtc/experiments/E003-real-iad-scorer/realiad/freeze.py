"""Freeze Real-IAD roles, select S0 views, and materialize their original bytes."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import platform
from zipfile import ZipFile

import PIL

from s0.geometry import MODEL_REVISION
from s0.manifest import DATASET_REVISION, ELIGIBLE, Manifest, View, hash_order, nested_samples
from s0.records import REAL, atomic_bytes, canonical, real_sources, sha_file

from .audit import MANIFEST_SHA256, MASK_POLICY, release_archives


SEED = 42
BANK_LIMIT = 32
CODES = dict(AK="pit", BX="deformation", CH="abrasion", HS="scratch", PS="damage",
             QS="missing parts", YW="foreign objects", ZW="contamination")


def verification(root, proof):
    archives = release_archives(root)
    parsed = json.loads(proof.read_bytes())
    observed = {row["name"]: {"sha256": row["sha256"], "bytes": row["bytes"]}
                for row in parsed["files"]}
    if (
        parsed["revision"] != DATASET_REVISION or parsed["dataset"] != "Real-IAD/Real-IAD"
        or Path(parsed["root"]).resolve() != root or len(parsed["files"]) != len(archives)
        or parsed["expected_manifest_sha256"] != MANIFEST_SHA256 or archives != observed
        or sha_file(proof.with_name("archives.tsv")) != MANIFEST_SHA256
    ):
        raise ValueError("independent archive verification differs from the pinned source release")
    return archives, f"{proof} SHA-256 {sha_file(proof)}; archives.tsv SHA-256 {MANIFEST_SHA256}"


def audited_catalog(root, directory, archives):
    rows = []
    fingerprints = {}
    index_stats = {}
    index = archives["realiad_jsons.zip"]
    for name, archive in sorted(archives.items()):
        if name == "realiad_jsons.zip":
            continue
        category = PurePosixPath(name).stem
        path = directory / f"{category}.jsonl"
        with path.open() as stream:
            header = json.loads(next(stream))
            batch = [json.loads(line) for line in stream]
        fingerprints[path.name] = sha_file(path)
        if (header["archive"] != name or header["archive_identity"] != archive
                or header["index_identity"] != index or header["dataset_revision"] != DATASET_REVISION
                or header.get("mask_policy") != MASK_POLICY):
            raise ValueError(f"audit evidence belongs to another release: {path}")
        index_stats[category] = {k: header[k] for k in ("index_member", "index_member_sha256")}
        for row in batch:
            if row["category"] != category:
                raise ValueError(f"inconsistent audit category in {path}")
            row.update(
                archive=name, archive_path=str(root / name),
                defect_type=CODES.get(row["official_view_code"]) if "filename_code" not in row else None,
            )
        rows.extend(batch)
    if len({row["view_id"] for row in rows}) != len(rows) or not rows:
        raise ValueError("audited releases must contain unique view IDs")
    return sorted(rows, key=lambda row: row["view_id"]), fingerprints, index_stats


def group_duplicates(rows):
    """Merge whole sample directories linked by exact container or decoded RGB identity."""
    parents = {row["object_id"]: row["object_id"] for row in rows}

    def root(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    hashes = defaultdict(list)
    for row in rows:
        hashes["source", row["source_sha256"]].append(row)
        if row["rgb_sha256"] is not None:
            hashes["rgb", row["rgb_sha256"]].append(row)
    conflicts = set()
    matched = defaultdict(list)
    for (kind, _), views in hashes.items():
        if len(views) < 2:
            continue
        matched[kind].append(views)
        first = views[0]["object_id"]
        for view in views[1:]:
            low, high = sorted((root(first), root(view["object_id"])))
            parents[high] = low
        labels = {(v["visibility"], v["mask_sha256"]) for v in views if v["visibility"] in ELIGIBLE}
        if len(labels) > 1:
            conflicts.update(v["view_id"] for v in views)

    groups = defaultdict(list)
    for row in rows:
        group = root(row["object_id"])
        row["group_id"] = group
        if row["view_id"] in conflicts:
            row["visibility_before_duplicate_review"] = row["visibility"]
            row["visibility"] = "excluded"
            row["visibility_evidence"] += "; exact duplicate image has incompatible labels or mask hashes"
        groups[group].append(row)
    evidence = {
        "source_duplicate_sets": len(matched["source"]), "rgb_duplicate_sets": len(matched["rgb"]),
        "label_conflict_views": len(conflicts),
        "cross_object_groups": sum(len({v["object_id"] for v in views}) > 1 for views in groups.values()),
    }
    return groups, evidence


def review_samples(rows):
    """Check official real-object capture groups before accepting invisible views."""
    objects = defaultdict(list)
    for row in rows:
        objects[row["object_id"]].append(row)
    unsupported = 0
    for views in objects.values():
        if len({row["capture_timestamp"] for row in views}) != 1:
            raise ValueError(f"camera timestamps disagree in sample {views[0]['object_id']}")
        if any(row["visibility"] == "visible" for row in views):
            continue
        for row in views:
            if row["visibility"] == "invisible":
                row.update(
                    visibility="excluded",
                    visibility_evidence="official OK view in NG sample with no valid positive sibling mask",
                )
                unsupported += 1
    return unsupported


def assign_roles(groups, categories, *, seed):
    ordered_categories = sorted(categories, key=lambda cat: hash_order(seed, "category", cat))
    if len(ordered_categories) != 30:
        raise ValueError(f"expected 30 release categories, found {len(ordered_categories)}")
    training, held_out = ordered_categories[:24], ordered_categories[24:]
    by_category = defaultdict(list)
    roles = {}
    for group, views in groups.items():
        present = {row["category"] for row in views}
        if len(present) != 1:
            roles[group] = "quarantine"
        else:
            by_category[views[0]["category"]].append(group)
    roles.update((group, "held-out") for category in held_out for group in by_category[category])
    for category in training:
        keys = sorted(by_category[category], key=lambda group: hash_order(seed, "object", group))
        first, second = len(keys) * 8 // 10, len(keys) * 9 // 10
        train, calibration, development = keys[:first], keys[first:second], keys[second:]
        development.sort(key=lambda group: hash_order(seed, "development", group))
        half = len(development) // 2
        bank_candidates = [group for group in train if all(
            view["visibility"] == "normal" for view in groups[group]
        )]
        bank_candidates.sort(key=lambda group: hash_order(seed, "bank", group))
        bank, reserved = set(), 0
        for group in bank_candidates:
            physical = len({row["object_id"] for row in groups[group]})
            if reserved + physical <= BANK_LIMIT:
                bank.add(group)
                reserved += physical
            if reserved == BANK_LIMIT:
                break
        roles.update((group, "bank" if group in bank else "train") for group in train)
        roles.update((group, "calibration") for group in calibration)
        roles.update((group, "design") for group in development[:half])
        roles.update((group, "confirmation") for group in development[half:])
    for group, views in groups.items():
        for row in views:
            row["role"] = roles[group]
            if roles[group] == "quarantine":
                row["quarantine_reason"] = "exact source or decoded RGB identity links different categories"
    return training, held_out


def as_view(row):
    return View(**{key: row[key] for key in (
        "view_id", "object_id", "category", "role", "source_sha256", "rgb_sha256",
        "mask_sha256", "visibility", "visibility_evidence",
    )})


def design_subset(manifest, size, *, seed):
    candidates = sorted(
        (view for view in manifest.views.values()
         if view.role == "design" and view.visibility in {"normal", "visible"}),
        key=lambda view: hash_order(seed, "design-view", view.view_id),
    )
    pools = defaultdict(deque)
    for view in candidates:
        pools[view.category, view.visibility].append(view)
    strata = sorted(
        ((category, state) for category in manifest.training_categories for state in ("normal", "visible")),
        key=lambda pair: (hash_order(seed, "category", pair[0]), hash_order(seed, pair[0], pair[1])),
    )
    if size < len(strata):
        raise ValueError("design subset cannot cover every class and visibility stratum")
    picks, groups, fingerprints = [], set(), set()
    while len(picks) < size:
        initial_count = len(picks)
        for stratum in strata:
            queue = pools[stratum]
            while queue:
                view = queue.popleft()
                group = manifest.groups[view.view_id]
                unique = {("source", view.source_sha256), ("rgb", view.rgb_sha256)}
                if group not in groups and unique.isdisjoint(fingerprints):
                    picks.append(view.view_id)
                    groups.add(group)
                    fingerprints.update(unique)
                    break
            else:
                if initial_count == 0:
                    raise ValueError(f"no independent eligible design view for stratum {stratum}")
            if len(picks) == size:
                return picks
        if len(picks) == initial_count:
            raise ValueError(f"insufficient independent eligible design views: {len(picks)}/{size}")


def copy_native(root, row, archive=None):
    """Write one catalog row's exact image and optional mask below root after hash checks."""
    if archive is None:
        with ZipFile(row["archive_path"]) as opened:
            return copy_native(root, row, opened)
    root = root.resolve()
    paths = []
    for kind, digest in (("image", row["source_sha256"]), ("mask", row["mask_sha256"])):
        member = row[f"{kind}_member"]
        if member is None:
            paths.append(None)
            continue
        relative = PurePosixPath(member)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"unsafe archive member: {member}")
        payload = archive.read(member)
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"original member no longer matches audit: {member}")
        path = root.joinpath(*relative.parts)
        if root not in path.resolve().parents:
            raise ValueError(f"native copy would escape its destination: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            if sha_file(path) != digest:
                raise ValueError(f"existing native copy differs from audit: {path}")
        else:
            atomic_bytes(path, payload)
        paths.append(path)
    return tuple(paths)


def materialize_archive(root, rows):
    with ZipFile(rows[0]["archive_path"]) as archive:
        # Use the container's physical order to limit seeks while sharing the data disk.
        rows.sort(key=lambda row: archive.getinfo(row["image_member"]).header_offset)
        return sum(path.stat().st_size for row in rows for path in copy_native(root, row, archive) if path)


def source_lock(manifest, catalog, evidence):
    views = []
    for view in manifest.views.values():
        record = asdict(view)
        row = catalog[view.view_id]
        record["image"] = "originals/" + row["image_member"]
        record["mask"] = "originals/" + row["mask_member"] if row["mask_member"] else None
        views.append(record)
    return dict(schema="e003-sources-v1", kind=REAL, dataset_revision=DATASET_REVISION,
                model_revision=MODEL_REVISION, release_evidence=evidence, views=views,
                training_categories=manifest.training_categories, held_out=manifest.held_out)


def split_counts(rows):
    counts = {}
    for category in sorted({row["category"] for row in rows}):
        by_role = defaultdict(list)
        for row in rows:
            if row["category"] == category:
                by_role[row["role"]].append(row)
        counts[category] = {
            role: dict(views=len(views), objects=len({v["object_id"] for v in views}),
                       groups=len({v["group_id"] for v in views}),
                       visibility=dict(Counter(v["visibility"] for v in views)))
            for role, views in by_role.items()
        }
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--verified", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--training-views", type=int, choices=(4096, 8192), default=4096)
    args = parser.parse_args()
    root, output = args.dataset_root.resolve(strict=True), args.output.resolve()
    if root == output or root in output.parents:
        raise ValueError("destination must be outside the read-only archive root")
    if (output / "lock.json").exists():
        raise ValueError(f"split is already frozen in {output}")
    archives, evidence = verification(root, args.verified.resolve(strict=True))
    rows, audit_hashes, index_stats = audited_catalog(root, args.audit, archives)
    unsupported = review_samples(rows)
    groups, duplicate_stats = group_duplicates(rows)
    training, held_out = assign_roles(groups, {row["category"] for row in rows}, seed=SEED)
    manifest = Manifest((as_view(row) for row in rows if row["role"] != "quarantine"),
                        dataset_revision=DATASET_REVISION, training_categories=training, held_out=held_out)
    nested = nested_samples(manifest, (128, args.training_views), seed=SEED)
    splits = dict(train=nested[args.training_views], design=design_subset(manifest, 512, seed=SEED), smoke=nested[128])
    catalog = {row["view_id"]: row for row in rows}
    needed = defaultdict(list)
    for key in (*splits["train"], *splits["design"]):
        row = catalog[key]
        needed[row["archive"]].append(row)
    print(f"selected {len(splits['train'])} train and {len(splits['design'])} design, "
          f"with {len(splits['smoke'])} nested smoke views", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        extracted_bytes = sum(pool.map(lambda bucket: materialize_archive(output / "originals", bucket),
                                       needed.values()))
    records = dict(
        schema="realiad-s0-data-v1", dataset_revision=DATASET_REVISION, dataset_root=str(root), seed=SEED,
        category_order=training + held_out, training_categories=training, held_out=held_out,
        audit_sha256=audit_hashes, index_members=index_stats, release_evidence=evidence,
        mask_policy=MASK_POLICY, mask_encoding_counts=dict(Counter(r["mask_encoding"] for r in rows if r["mask_member"])),
        sample_review=dict(invalid_timestamps=0, invisible_without_a_positive_sibling=unsupported,
                           conflicting_code_views=sum("filename_code" in row for row in rows)),
        python_version=platform.python_version(), pillow_version=PIL.__version__,
        code_sha256={file.name: sha_file(file) for file in sorted(Path(__file__).parent.glob("*.py"))},
        role_counts=split_counts(rows), duplicate_review=duplicate_stats,
        excluded_reasons=dict(Counter(row["visibility_evidence"] for row in rows if row["visibility"] == "excluded")),
        original_views=len(rows), original_objects=len({r["object_id"] for r in rows}),
        original_masks=sum(row["mask_member"] is not None for row in rows), extracted_bytes=extracted_bytes,
        selection={role: split_counts([catalog[key] for key in keys]) for role, keys in splits.items()},
    )
    payloads = {
        "sources.json": canonical(source_lock(manifest, catalog, evidence)),
        "splits.json": canonical(splits),
        "catalog.jsonl": b"".join(canonical(row) for row in rows),
    }
    for role in ("design", "calibration"):
        payloads[f"catalog-{role}.jsonl"] = b"".join(canonical(row) for row in rows if row["role"] == role)
    for name, payload in payloads.items():
        path = output / name
        if path.exists():
            if sha_file(path) != hashlib.sha256(payload).hexdigest():
                raise ValueError(f"existing split record differs from this freeze: {path}")
        else:
            atomic_bytes(path, payload)
    records["files"] = {name: sha_file(output / name) for name in payloads}
    checked = real_sources(output / "sources.json", records["files"]["sources.json"], output)
    for role in ("train", "design"):
        checked.originals(splits[role][0], role)
    atomic_bytes(output / "lock.json", canonical(records))
    print(f"materialized {extracted_bytes} bytes from {len(needed)} archives; "
          f"split lock SHA-256 {sha_file(output / 'lock.json')}", flush=True)
    for name, digest in records["files"].items():
        print(f"{digest}  {name}", flush=True)


if __name__ == "__main__":
    main()
