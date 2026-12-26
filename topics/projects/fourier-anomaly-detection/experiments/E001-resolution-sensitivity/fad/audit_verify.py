"""Read back frozen E001 artifacts and verify every retained image and mask."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path

from .data import A2_DEVELOPMENT, file_sha256, load_mask, load_rgb, read_manifest


def check_row(row):
    rgb = load_rgb(row)
    mask = load_mask(row)
    if rgb.size[::-1] != mask.shape or int(mask.sum()) != row["mask_pixels"]:
        raise ValueError(f"RGB, mask and area disagree after readback: {row['id']}")
    return row["dataset"], row["category"]


def check_membership(manifest, source, lock):
    source_path = source / "sources.json"
    if lock["source_audit_sha256"] != file_sha256(source_path):
        raise ValueError("source audit index digest changed")
    accepted_by_id = {r["id"]: r for r in manifest}
    audited_by_id = {}
    for category in json.loads(source_path.read_bytes())["categories"]:
        audit_path = source / f"{category['dataset']}-{category['category']}.jsonl"
        if category["row_audit_sha256"] != file_sha256(audit_path):
            raise ValueError(f"audit digest changed: {audit_path}")
        with audit_path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["id"] in audited_by_id:
                    raise ValueError(f"duplicate source ID: {row['id']}")
                audited_by_id[row["id"]] = row
    if len(audited_by_id) != lock["rows_audited"]:
        raise ValueError("source audit size changed")
    for immutable_key in ("group", "official_pool", "file_sha256", "rgb_sha256", "label", "mask_sha256", "mask_pixels"):
        if any(r[immutable_key] != audited_by_id[r["id"]][immutable_key] for r in manifest):
            raise ValueError(f"frozen row differs from source audit in {immutable_key}")

    # Recompute the real-sample partition from the complete source index, not the
    # frozen order. The audited run had no duplicate groups to quarantine.
    if lock["isolated_groups"] != 0:
        raise ValueError("this readback check requires a zero duplicate-quarantine run")
    ranked = defaultdict(list)
    for row in audited_by_id.values():
        if row["official_pool"] != "test":
            continue
        if row["dataset"] == "a2":
            expected = "dev" if row["category"] in A2_DEVELOPMENT else "confirm"
            if accepted_by_id[row["id"]]["role"] != expected:
                raise ValueError(f"wrong A2 evaluation phase: {row['id']}")
        elif row["camera"] == "C1" and (row["object_code"] == "OK" or row["mask_pixels"] > 0):
            ranked[row["category"], row["label"]].append(row)
    for (category, label), pool in ranked.items():
        stratum = "visible_anomaly" if label else "normal"
        ranked_ids = sorted(
            (sha256(f"E001/42/real/{category}/test/{stratum}/{r['group']}".encode()).hexdigest(),
             r["canonical_path"], r["id"])
            for r in pool
        )
        for rank, (digest, _, row_id) in enumerate(ranked_ids, start=1):
            selected = accepted_by_id.get(row_id)
            if rank > 128:
                if selected is not None:
                    raise ValueError(f"Real-IAD row exceeds the cap: {row_id}")
                continue
            expected = "dev" if rank % 2 else "confirm"
            if selected is None or (selected["role"], selected["rank"], selected["rank_sha256"]) != (
                expected, rank, digest,
            ):
                raise ValueError(f"incorrect Real-IAD test order or role: {row_id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--workers", choices=range(1, 5), type=int, default=2)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("set CUDA_VISIBLE_DEVICES='' for CPU execution")
    lock = json.loads((args.frozen / "lock.json").read_bytes())
    for name, digest in lock["sha256"].items():
        if file_sha256(args.frozen / name) != digest:
            raise ValueError(f"frozen bytes changed: {name}")
    rows = read_manifest(args.frozen / "manifest.jsonl", lock["sha256"]["manifest.jsonl"])
    if len(rows) != lock["rows_retained"]:
        raise ValueError("frozen manifest size changed")
    check_membership(rows, Path(lock["source_audit_path"]), lock)
    counts = defaultdict(int)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for category in pool.map(check_row, rows, chunksize=4):
            counts[category] += 1
    for (dataset, category), count in sorted(counts.items()):
        print(f"{dataset}/{category}: read {count} RGB/mask pairs", flush=True)
    print(f"verified hashes, partitions and all {sum(counts.values())} RGB/mask pairs", flush=True)


if __name__ == "__main__":
    main()
