"""Freeze and verify E001 P0 data roles from audited originals."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path

from .audit_history import Exposure
from .audit_sources import json_dump, jsonl_dump
from .data import A2_DEVELOPMENT, ROLES, file_sha256, read_manifest, validate_manifest
from .geometry import ARMS, geometry


def _group_rows(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    return groups


def duplicate_groups(rows):
    """Isolate cross-group equality before ranking so the search cannot leak across roles."""
    duplicate_sets, isolated = [], set()
    for field in ("file_sha256", "rgb_sha256"):
        clusters = defaultdict(list)
        for row in rows:
            if row.get(field):
                clusters[row[field]].append(row)
        for digest, same in sorted(clusters.items()):
            if len(same) < 2:
                continue
            groups = sorted({r["group"] for r in same})
            conflict = len(groups) > 1 or len({(r["label"], r["mask_sha256"]) for r in same}) > 1
            duplicate_sets.append(dict(
                field=field, sha256=digest, groups=groups, isolated=conflict,
                ids=sorted(r["id"] for r in same),
                pools=sorted({r["official_pool"] for r in same}),
            ))
            if conflict:
                isolated.update(groups)
    return isolated, duplicate_sets


def rank_key(row):
    stratum = "normal" if row["label"] == 0 else "visible_anomaly"
    key = "/".join(("E001", "42", row["dataset"], row["category"], row["official_pool"], stratum, row["group"]))
    return sha256(key.encode("utf-8")).hexdigest(), row["canonical_path"]


def ranked_groups(candidates):
    by_pool = defaultdict(list)
    for rows in candidates:
        first = min(rows, key=lambda row: row["canonical_path"])
        key = first["dataset"], first["category"], first["official_pool"], first["label"]
        by_pool[key].append((rank_key(first), rows))
    for key, groups in by_pool.items():
        groups.sort(key=lambda entry: entry[0])
        by_pool[key] = [(i, rank_digest, rows) for i, ((rank_digest, _), rows) in enumerate(groups, start=1)]
    return by_pool


def _retained_a2(rows, issues):
    usable = []
    first = rows[0]
    digests = set()
    for row in sorted(rows, key=lambda r: (r["lighting"] != "standard", r["canonical_path"])):
        if row["label"] and row["mask_pixels"] == 0:
            issues.append(_exclusion(row, "a2_empty_anomaly_mask", blocking=True))
            continue
        if row["rgb_sha256"] in digests:
            issues.append(_exclusion(row, "redundant_same_group_rgb"))
            continue
        digests.add(row["rgb_sha256"])
        if first["official_pool"] == "test" or row["lighting"] == "standard":
            usable.append(row)
    return usable


def _exclusion(row, reason, **extras):
    return dict(
        id=row["id"], group=row["group"], dataset=row["dataset"], category=row["category"],
        official_pool=row["official_pool"], image=row["canonical_path"], camera=row["camera"],
        reason=reason, **extras,
    )


def _retained_real(rows, issues):
    c1, = (r for r in rows if r["camera"] == "C1")
    for row in rows:
        if row["label"] and row["mask_pixels"] == 0:
            issues.append(_exclusion(row, "real_empty_anomaly_mask"))
    if c1["object_code"] == "OK":
        if any(r["label"] for r in rows):
            issues.append(_exclusion(c1, "normal_object_anomaly_conflict", blocking=True))
            return []
        return [c1]
    if c1["official_pool"] == "train":
        issues.append(_exclusion(c1, "train_not_all_views_normal"))
    elif c1["mask_pixels"]:
        return [c1]
    elif not c1["label"]:
        reason = "c1_invisible_other_view_visible" if any(r["mask_pixels"] for r in rows) else "abnormal_all_views_empty"
        issues.append(_exclusion(c1, reason))
    return []


def eligible_groups(rows, isolated):
    groups, exclusions = [], []
    for group, members in sorted(_group_rows(rows).items()):
        errors = [r for r in members if "audit_error" in r]
        if errors:
            exclusions.extend(_exclusion(r, "source_raster_error", detail=r["audit_error"], blocking=True) for r in errors)
        if group in isolated:
            exclusions.extend(_exclusion(r, "exact_duplicate_group_quarantine") for r in members)
        if errors or group in isolated:
            continue
        retained = _retained_a2 if members[0]["dataset"] == "a2" else _retained_real
        selected = retained(members, exclusions)
        if selected:
            groups.append(selected)
    return groups, exclusions


def assignments(key, ranked):
    dataset, category, official_pool, _ = key
    if official_pool == "validation":
        return [("cal", entry) for entry in ranked]
    if official_pool == "test":
        if dataset == "a2":
            role = "dev" if category in A2_DEVELOPMENT else "confirm"
            return [(role, entry) for entry in ranked]
        return [("dev" if entry[0] % 2 else "confirm", entry) for entry in ranked[:128]]
    supports = dict(zip(("ref", "ref2", "ref3"), ranked[:3]))
    calibration = []
    if dataset == "real":
        calibration.extend(ranked[3:35])
        for role in ("ref3", "ref2"):
            if len(calibration) < 19 and role in supports:
                calibration.append(supports.pop(role))
    return [*supports.items(), *(("cal", entry) for entry in calibration)]


def freeze_rows(candidates, exposure):
    manifest = []
    for key, ranked in sorted(ranked_groups(candidates).items()):
        for role, (rank, digest, rows) in assignments(key, ranked):
            area, width, height = max(
                ((r["mask_pixels"], r["width"], r["height"]) for r in rows),
                key=lambda item: item[0] / (item[1] * item[2]),
            )
            group_stratum = "normal" if area == 0 else "tiny" if 400 * area < width * height else "other_anomaly"
            for row in rows:
                row = dict(row, role=role, rank=rank, rank_sha256=digest, group_stratum=group_stratum)
                exposure.annotate(row)
                manifest.append(row)
    manifest.sort(key=lambda r: (
        r["dataset"], r["category"], ROLES.index(r["role"]), r["label"], r["rank"], r["canonical_path"],
    ))
    return manifest


def _tally(rows):
    groups = _group_rows(rows)
    exposure_images = Counter(r["historical_exposure"] for r in rows)
    exposure_groups = Counter(
        "seen_exact_image" if any(r["historical_image_sources"] for r in members)
        else "seen_other_view" if any(r["historical_group_sources"] for r in members)
        else "unknown"
        for members in groups.values()
    )
    tally = dict(
        images=len(rows), normal_images=sum(r["label"] == 0 for r in rows),
        anomaly_images=sum(r["label"] == 1 for r in rows), tiny_images=sum(r["tiny"] for r in rows),
        groups=len(groups), normal_groups=sum(m[0]["label"] == 0 for m in groups.values()),
        anomaly_groups=sum(m[0]["label"] == 1 for m in groups.values()),
        tiny_groups=sum(m[0]["group_stratum"] == "tiny" for m in groups.values()),
        groups_with_tiny_image=sum(any(r["tiny"] for r in m) for m in groups.values()),
        exposure_images=dict(exposure_images), exposure_groups=dict(exposure_groups),
    )
    for name, predicate in (("normal", lambda r: not r["label"]), ("tiny", lambda r: r["tiny"])):
        sizes = [sum(predicate(row) for row in members) for members in groups.values()]
        effective_groups = sum(n > 0 for n in sizes)
        tally[f"{name}_one_group_fraction"] = 1 / effective_groups if effective_groups else None
        tally[f"{name}_max_group_image_fraction"] = max(sizes) / sum(sizes) if sum(sizes) else None
        tally[f"{name}_zero_error_upper_95"] = 1 - .05 ** (1 / effective_groups) if effective_groups else None
    return tally


def _geometry(width, height):
    return {
        arm: dict(
            **asdict(meta), patch_grid=meta.grid_shape(14), merged_grid=meta.grid_shape(28),
        )
        for arm in ARMS for meta in (geometry(width, height, arm),)
    }


def summarize(manifest, audited, exclusions):
    by_class = defaultdict(list)
    raw = defaultdict(list)
    by_reason = defaultdict(Counter)
    for row in audited:
        raw[row["dataset"], row["category"]].append(row)
    for row in manifest:
        by_class[row["dataset"], row["category"]].append(row)
    for item in exclusions:
        by_reason[item["dataset"], item["category"]][item["reason"]] += 1
    classes = {}
    for (dataset, category), rows in sorted(by_class.items()):
        original = raw[dataset, category]
        grouped_raw = _group_rows(original)
        roles = {}
        for role in ROLES:
            sample = [r for r in rows if r["role"] == role]
            roles[role] = _tally(sample)
            if role in {"dev", "confirm"}:
                roles[role]["lighting"] = {
                    light: _tally([r for r in sample if r["lighting"] == light])
                    for light in sorted({r["lighting"] for r in sample})
                }
            elif role == "cal":
                count = roles[role]["normal_groups"]
                roles[role]["threshold_order_statistic_1based"] = math.ceil(0.95 * (count + 1)) if count >= 19 else None
        sizes = sorted({(r["width"], r["height"]) for r in rows})
        classes[f"{dataset}/{category}"] = dict(
            roles=roles,
            shape={f"{w}x{h}": _geometry(w, h) for w, h in sizes},
            audited_images=len(original), audited_groups=len(grouped_raw),
            audited_images_by_pool=dict(Counter(r["official_pool"] for r in original)),
            audited_groups_by_pool=dict(Counter(m[0]["official_pool"] for m in grouped_raw.values())),
            exclusion_reasons=dict(by_reason[dataset, category]),
        )
    return classes


def _scan_rows(source):
    receipt = json.loads((source / "sources.json").read_bytes())
    if receipt["errors"]:
        raise ValueError("source audit has unresolved errors")
    rows, ids = [], set()
    for summary in receipt["categories"]:
        path = source / f"{summary['dataset']}-{summary['category']}.jsonl"
        if file_sha256(path) != summary["row_audit_sha256"]:
            raise ValueError(f"source audit digest changed: {path}")
        with path.open(encoding="utf-8") as stream:
            selected = [json.loads(line) for line in stream]
        if len(selected) != summary["rows"]:
            raise ValueError(f"source audit row count changed: {path}")
        for row in selected:
            if row["id"] in ids or row["dataset"] != summary["dataset"] or row["category"] != summary["category"]:
                raise ValueError(f"duplicate or misclassified source audit row: {row['id']}")
            ids.add(row["id"])
        rows.extend(selected)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-runs", type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("set CUDA_VISIBLE_DEVICES='' for CPU execution")
    args.output.mkdir()
    rows = _scan_rows(args.source_audit)
    isolated, duplicate_sets = duplicate_groups(rows)
    candidates, exclusions = eligible_groups(rows, isolated)
    jsonl_dump(args.output / "duplicates.jsonl", duplicate_sets)
    jsonl_dump(args.output / "exclusions.jsonl", exclusions)
    if any(item.get("blocking") for item in exclusions):
        raise SystemExit("source audit found blocking exclusions; see exclusions.jsonl")
    exposure = Exposure.read(args.historical_runs)
    json_dump(args.output / "historical-sources.json", exposure.evidence)
    for row in rows:
        if row["dataset"] == "real":
            exposure.annotate(row)
    manifest = freeze_rows(candidates, exposure)
    validate_manifest(manifest)
    classes = summarize(manifest, rows, exclusions)
    required_classes = {f"{r['dataset']}/{r['category']}" for r in rows}
    if set(classes) != required_classes or any(not c["roles"]["ref"]["images"] for c in classes.values()):
        raise SystemExit("some audited classes have no qualified primary reference")
    json_dump(args.output / "summary.json", classes)
    for name, selected in (
        ("manifest", manifest),
        ("supports", [row for row in manifest if row["role"] not in {"dev", "confirm"}]),
        ("confirmation", [row for row in manifest if row["role"] == "confirm"]),
    ):
        path = args.output / f"{name}.jsonl"
        jsonl_dump(path, selected)
        digest = file_sha256(path)
        if read_manifest(path, digest) != selected:
            raise ValueError(f"manifest changed on round trip: {path}")
        print(f"{name} {len(selected)} images {digest}", flush=True)
    artifacts = {p.name: file_sha256(p) for p in sorted(args.output.iterdir())}
    json_dump(args.output / "lock.json", dict(
        source_audit_path=str(args.source_audit.resolve()),
        source_audit_sha256=file_sha256(args.source_audit / "sources.json"),
        rows_audited=len(rows), rows_retained=len(manifest), isolated_groups=len(isolated),
        repeat_sets=len(duplicate_sets), exclusion_records=len(exclusions), sha256=artifacts,
        rank_rule="UTF-8 SHA-256 of E001/42/{dataset}/{category}/{official_pool}/{normal|visible_anomaly}/{group}",
        rank_tie_break="canonical relative path",
    ))
    print(f"source {len(rows)} images, {len(duplicate_sets)} duplicate sets, {len(isolated)} isolated groups", flush=True)


if __name__ == "__main__":
    main()
