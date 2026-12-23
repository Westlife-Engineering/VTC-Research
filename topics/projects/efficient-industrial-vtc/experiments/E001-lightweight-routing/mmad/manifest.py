"""Verify MMAD assets and build a VQA manifest from the verified inventory."""

import argparse
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path, PurePosixPath
import tempfile
import zipfile
import zlib

from . import TASKS, TASK_ALIASES, format_question, normalize_source, option_letters

GITHUB_REVISION = "49db95b39b49acd344c7b915d0b422b09d303102"
HF_REVISION = "13e5c0e403fb9c9a09babfab20027bc03736fb97"
ANNOTATION_SHA = "c219c6b0c8794c017519d398374b72522fe18649d0fbac1bc0c563501de08143"
ARCHIVE_HASHES = {
    "DS-MVTec.zip": "1b0ff7b548021e977a755b02167c069dc03e701718d4436e635071f7e1f899f3",
    "GoodsAD.zip": "d80d03b2f4c9d8ab8f54322d0bcd48ef407e27bca8199c4abdd3a4e3112c29ef",
    "MVTec-AD.zip": "0a4ff072fafcfc4bccce68c0657b5d3890cb3c01737c66ab36259f806438faf2",
    "MVTec-LOCO.zip": "e2bbcb234fcb7478199dde32a861642eadade7c10ea762958bc7d762f3cd82e9",
    "VisA.zip": "f8a0511b7c2231fbfc16d59f1e00fc20c6eafcaff262b3f64805273e404a2e24",
}
PILLS = ("DS-MVTec/pill/image/good/008.png", "MVTec-AD/pill/test/good/008.png")
BINARY = TASKS[0]


def unique_object(items):
    record = {}
    for key, value in items:
        if key in record:
            raise ValueError(f"Duplicate JSON key {key!r}")
        record[key] = value
    return record


def load_annotation(root):
    raw = (root / "mmad.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != ANNOTATION_SHA:
        raise ValueError(f"Annotation SHA-256 mismatch: {sha}")
    annotations = json.loads(raw, object_pairs_hook=unique_object)
    if len(annotations) != 8366 or sum(len(x["conversation"]) for x in annotations.values()) != 39670:
        raise ValueError("Corrected-release question or query count mismatch")
    if PILLS[0] in annotations or PILLS[1] not in annotations:
        raise ValueError("Corrected pill query key missing or superseded key present")
    return annotations


def path_parts(image_id):
    path = PurePosixPath(image_id)
    if path.is_absolute() or ".." in path.parts or image_id != path.as_posix() or len(path.parts) < 5:
        raise ValueError(f"Invalid MMAD relative path: {image_id!r}")
    return path.parts


def check_reference(query_id, ref, same_product=False):
    query = path_parts(query_id)
    parts = path_parts(ref)
    if (parts[:2] != (normalize_source(query[0]), query[1])
            or parts[2:-1] != ("train", "good") or ref == query_id):
        raise ValueError(f"Invalid normal reference: {query_id}: {ref}")
    if same_product and parts[-1].split("_")[0] != query[-1].split("_")[0]:
        raise ValueError(f"Uncorrected GoodsAD same-product reference: {query_id}: {ref}")


def normalize_questions(image_id, items):
    for index, item in enumerate(items, 1):
        original = item["type"]
        task = TASK_ALIASES.get(original, original)
        options = item["Options"]
        if (task not in TASKS or not options or tuple(options) != tuple(option_letters(options))
                or item["Answer"] not in options or not all(isinstance(text, str) for text in options.values())
                or not isinstance(item["Question"], str) or not item["Question"]):
            raise ValueError(f"Malformed MMAD item: {image_id} question {index}")
        yield {
            "id": f"{image_id}#q{index:03d}",
            "task": task,
            "original_task": original,
            "prompt": format_question(item["Question"], options),
            "answer": item["Answer"],
            "options": list(options.values()),
        }


def archive_members(root):
    members = {}
    for name in ARCHIVE_HASHES:
        source = Path(name).stem
        with zipfile.ZipFile(root / name) as archive:
            for member in archive.infolist():
                if member.is_dir() or not member.filename.startswith(f"{source}/"):
                    continue
                if member.filename in members:
                    raise ValueError(f"Duplicate archive member {member.filename}")
                members[member.filename] = (member.file_size, member.CRC)
    return members


def file_fingerprint(path):
    sha = hashlib.sha256()
    crc = 0
    before = path.stat()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
            crc = zlib.crc32(block, crc)
    after = path.stat()
    if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
        raise ValueError(f"File changed while hashing: {path}")
    return sha.hexdigest(), crc, after.st_size, after.st_mtime_ns


@contextmanager
def atomic_writer(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        suffix=".tmp", delete=False,
    ) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            handle.flush()
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()


def write_record(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_archive_hashes(checksums, root):
    observed = {}
    for line in checksums.read_text().splitlines():
        sha, filename = line.split(maxsplit=1)
        path = Path(filename)
        if path.parent != root or path.name not in ARCHIVE_HASHES or path.name in observed:
            raise ValueError(f"Unexpected archive in {checksums}: {filename}")
        observed[path.name] = sha
    if observed != ARCHIVE_HASHES:
        raise ValueError(f"{checksums}: archive SHA-256 mismatch or incomplete")
    return observed


def audit(root, directory, checksums):
    annotations = load_annotation(root)
    members = archive_members(root)
    archives = read_archive_hashes(checksums, root)
    images = root / "images"
    ref_ids = set()
    source_counts = Counter()
    path_sources = Counter()
    path_task_counts = {}
    class_counts = {}
    correction_conflicts = []
    goods_random_same_product = 0
    goods_similar_ref_counts = Counter()
    detection_missing = 0

    for image_id, sample in annotations.items():
        parts = path_parts(image_id)
        source = normalize_source(parts[0])
        category = parts[1]
        if sample["image_path"] not in (image_id, "/".join(parts[2:])):
            raise ValueError(f"Query key and image_path mismatch: {image_id}")

        ref = sample["random_templates"][0]
        check_reference(image_id, ref)
        ref_ids.add(ref)
        source_counts[source] += 1
        path_sources[parts[0]] += 1
        class_counts.setdefault(source, Counter())[category] += 1
        counts = path_task_counts.setdefault(source, Counter())
        detection_count = 0
        for q in normalize_questions(image_id, sample["conversation"]):
            counts[q["task"]] += 1
            if q["task"] != BINARY:
                continue
            detection_count += 1
            semantic = q["options"][ord(q["answer"]) - ord("A")].strip().lower().rstrip(".")
            if semantic not in ("yes", "no"):
                raise ValueError(f"Anomaly Detection answer is neither Yes nor No: {q['id']}")
            if ("good" in image_id) != (semantic == "no"):
                correction_conflicts.append({
                    "id": q["id"],
                    "path_group": "normal" if "good" in image_id else "abnormal",
                    "annotation_answer": semantic,
                })
        detection_missing += int(detection_count == 0)
        if detection_count > 1:
            raise ValueError(f"Multiple Anomaly Detection items for {image_id}")

        if source == "GoodsAD":
            matches = sample["similar_templates"]
            if not matches:
                raise ValueError(f"Missing corrected GoodsAD similar reference: {image_id}")
            for match in matches:
                check_reference(image_id, match, same_product=True)
                if match not in members or not (images / match).is_file():
                    raise ValueError(f"Corrected GoodsAD reference absent: {match}")
            goods_similar_ref_counts[len(matches)] += 1
            goods_random_same_product += int(parts[-1].split("_")[0] == Path(ref).name.split("_")[0])

    total_bytes = 0
    inventory = directory / "image_inventory.jsonl"
    by_hash = {}
    with atomic_writer(inventory) as handle:
        for image_id in sorted(set(annotations) | ref_ids):
            path = images / image_id
            if images not in path.resolve().parents:
                raise ValueError(f"Image resolves outside the dataset root: {image_id}")
            sha, crc, size, mtime = file_fingerprint(path)
            if size <= 0 or (size, crc) != members.get(image_id):
                raise ValueError(f"Image does not match its release archive member: {image_id}")
            write_record(handle, {
                "id": image_id, "sha256": sha, "crc32": f"{crc:08x}",
                "bytes": size, "mtime_ns": mtime,
            })
            by_hash.setdefault(sha, []).append(image_id)
            total_bytes += size

    same_query_ref = []
    duplicate_query_bytes = []
    query_shas = {}
    for sha, ids in by_hash.items():
        queries = [image_id for image_id in ids if image_id in annotations]
        query_shas.update((image_id, sha) for image_id in ids)
        if len(queries) > 1:
            duplicate_query_bytes.append(queries)
    for image_id, sample in annotations.items():
        reference = sample["random_templates"][0]
        if query_shas[image_id] == query_shas[reference]:
            same_query_ref.append((image_id, reference))

    report = {
        "github_revision": GITHUB_REVISION,
        "hf_revision": HF_REVISION,
        "dataset_root": str(root),
        "annotation_sha256": ANNOTATION_SHA,
        "archives_sha256": archives,
        "archive_checksums_file": str(checksums),
        "inventory_sha256": hashlib.sha256(inventory.read_bytes()).hexdigest(),
        "query_count": len(annotations),
        "question_count": sum(len(sample["conversation"]) for sample in annotations.values()),
        "source_query_counts": source_counts,
        "original_source_query_counts": path_sources,
        "source_task_counts": path_task_counts,
        "source_category_counts": class_counts,
        "policy": "random_templates[0]",
        "unique_selected_references": len(ref_ids),
        "unique_files_hashed": len(set(annotations) | ref_ids),
        "unique_content_hashes": len(by_hash),
        "selected_file_bytes": total_bytes,
        "duplicate_query_bytes": duplicate_query_bytes,
        "identical_query_reference": same_query_ref,
        "corrected_pill_key": PILLS[1],
        "goods_similar_reference_counts_per_query": goods_similar_ref_counts,
        "goods_random_reference_same_product": goods_random_same_product,
        "images_without_anomaly_detection_question": detection_missing,
        "anomaly_detection_label_conflicts_vs_official_path": correction_conflicts,
    }
    with atomic_writer(directory / "asset_audit.json") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({
        "query_count": report["query_count"],
        "question_count": report["question_count"],
        "unique_files_hashed": report["unique_files_hashed"],
        "inventory_sha256": report["inventory_sha256"],
    }))


def build_manifest(root, directory, output):
    annotations = load_annotation(root)
    report = json.loads((directory / "asset_audit.json").read_text())
    if report["dataset_root"] != str(root) or report["annotation_sha256"] != ANNOTATION_SHA:
        raise ValueError("Asset audit dataset differs from the selected dataset")
    payload = (directory / "image_inventory.jsonl").read_bytes()
    if hashlib.sha256(payload).hexdigest() != report["inventory_sha256"]:
        raise ValueError("Image inventory SHA-256 differs from the asset audit")
    inventory = {}
    for line in payload.splitlines():
        row = json.loads(line)
        if row["id"] in inventory:
            raise ValueError(f"Duplicate image key in inventory: {row['id']}")
        inventory[row["id"]] = row

    @lru_cache(maxsize=None)
    def verified_path(image_id):
        record = inventory[image_id]
        path = root / "images" / image_id
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (record["bytes"], record["mtime_ns"]):
            raise ValueError(f"Asset changed since SHA-256 fingerprinting: {path}")
        return str(path), record["sha256"]

    with atomic_writer(output) as handle:
        for image_id, sample in annotations.items():
            parts = path_parts(image_id)
            query_path, query_sha = verified_path(image_id)
            ref = sample["random_templates"][0]
            ref_path, ref_sha = verified_path(ref)
            normal = "good" in image_id
            write_record(handle, {
                "id": image_id,
                "unit": image_id,
                "source": normalize_source(parts[0]),
                "category": parts[1],
                "view": None,
                "split": "mmad",
                "visible": int(not normal),
                "status": "normal" if normal else "abnormal",
                "image": query_path,
                "mask": None,
                "sha256": query_sha,
                "reference": ref_path,
                "reference_id": ref,
                "reference_sha256": ref_sha,
                "questions": list(normalize_questions(image_id, sample["conversation"])),
            })
    print(f"{hashlib.sha256(output.read_bytes()).hexdigest()}  {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="MMAD dataset root")
    parser.add_argument("--audit-dir", required=True, type=Path, help="Raw audit directory")
    mode = parser.add_subparsers(dest="mode", required=True)
    check = mode.add_parser("audit", help="Validate and fingerprint the benchmark inputs")
    check.add_argument("--archive-checksums", required=True, type=Path)
    build = mode.add_parser("build", help="Generate manifest from an existing asset audit")
    build.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.mode == "audit":
        audit(root, args.audit_dir, args.archive_checksums.resolve())
    else:
        build_manifest(root, args.audit_dir, args.output)


if __name__ == "__main__":
    main()
