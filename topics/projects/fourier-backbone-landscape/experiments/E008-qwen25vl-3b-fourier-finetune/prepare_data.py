#!/usr/bin/env python3
"""Stage the locked E008 data and publish only a fully validated train manifest."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile

from PIL import Image


LOCK_PATH = Path(__file__).with_name("data.lock.json")
CHUNK_SIZE = 1024 * 1024
IMAGE_MARKER = "<image>"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, payload):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    tmp.replace(path)


def verify_file(path, entry):
    if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
        raise ValueError(f"Size or SHA-256 differs from the lock: {path}")


def fetch(path, entry, source, endpoint):
    if path.is_file():
        verify_file(path, entry)
        return

    partial = path.with_name(path.name + ".part")
    if not partial.is_file() or partial.stat().st_size != entry["bytes"]:
        url = (
            f"{endpoint.rstrip('/')}/datasets/{source['repo']}/resolve/"
            f"{source['revision']}/{entry['path']}"
        )
        subprocess.run(
            [
                "curl", "--fail", "--location", "--retry", "6", "--retry-delay", "5",
                "--connect-timeout", "20", "--continue-at", "-", "--output", str(partial),
                url,
            ],
            check=True,
        )
    verify_file(partial, entry)
    partial.replace(path)


def relative_path(path):
    if not isinstance(path, str) or "\\" in path or "\x00" in path:
        raise ValueError(f"Invalid image path: {path!r}")
    relative = PurePosixPath(path)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"Image path is not relative to image root: {path!r}")
    return relative.as_posix()


def inside(root, name):
    path = root / name
    if root not in path.resolve().parents:
        raise ValueError(f"Path resolves outside its data directory: {name!r}")
    return path


def extract(archive, image_root):
    names = {}
    with tarfile.open(archive, "r|gz") as pack:
        for member in pack:
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"Unsupported tar member: {member.name!r}")

            name = relative_path(member.name)
            path = inside(image_root, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".e008-part")
            digest = hashlib.sha256()
            with pack.extractfile(member) as src, partial.open("wb") as dst:
                for chunk in iter(lambda: src.read(CHUNK_SIZE), b""):
                    digest.update(chunk)
                    dst.write(chunk)
            file_hash = digest.hexdigest()
            if path.exists():
                if not path.is_file() or sha256(path) != file_hash:
                    raise ValueError(f"Conflicting bytes for archive member: {name}")
                partial.unlink()
            else:
                partial.replace(path)
            names[name] = file_hash
    if not names:
        raise ValueError(f"Archive contained no files: {archive}")
    return names


def load_receipt(path, entry):
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt["archive_sha256"] != entry["sha256"] or not receipt["file_sha256"]:
        raise ValueError(f"Receipt does not identify the locked archive: {path}")
    return receipt["file_sha256"]


def primary_paths(root, source, endpoint):
    image_root = root / "images"
    image_root.mkdir(exist_ok=True)
    scratch = root / "downloads"
    scratch.mkdir(exist_ok=True)
    receipts = root / "archive-receipts"
    receipts.mkdir(exist_ok=True)
    annotation = root / Path(source["annotation"]["path"]).name
    files = {}
    if endpoint:
        fetch(annotation, source["annotation"], source, endpoint)
    else:
        verify_file(annotation, source["annotation"])

    for entry in source["archives"]:
        name = Path(entry["path"]).name
        receipt_path = receipts / (name + ".json")
        archive = scratch / name
        if receipt_path.is_file():
            extracted = load_receipt(receipt_path, entry)
        else:
            if endpoint:
                fetch(archive, entry, source, endpoint)
            else:
                verify_file(archive, entry)
            print(f"Extracting {name}", flush=True)
            extracted = extract(archive, image_root)
            atomic_json(
                receipt_path, {"archive_sha256": entry["sha256"], "file_sha256": extracted}
            )
        for path, digest in extracted.items():
            if path in files and files[path] != digest:
                raise ValueError(f"Conflicting archive receipts for {path}")
            files[path] = digest
        if archive.exists():
            archive.unlink()
    return annotation, image_root, files


def images_in(row):
    images = row.get("image")
    if images is None or images == "":
        return []
    if isinstance(images, str):
        return [relative_path(images)]
    if isinstance(images, list):
        return [relative_path(image) for image in images]
    raise ValueError(f"Unsupported image field: {type(images).__name__}")


def normalize_single_image(conversations):
    if not isinstance(conversations, list) or len(conversations) < 2:
        raise ValueError("Expected a conversation with at least two turns")
    turns = []
    human_turns = []
    for turn in conversations:
        role = turn["from"]
        value = turn["value"]
        if role not in {"human", "gpt", "system"} or not isinstance(value, str):
            raise ValueError(f"Unsupported conversation turn: {role!r}")
        if role == "human":
            human_turns.append(len(turns))
        elif IMAGE_MARKER in value:
            raise ValueError("An image marker occurs outside a human turn")
        turns.append({"from": role, "value": value})
    if not human_turns or not any(turn["from"] == "gpt" for turn in turns):
        raise ValueError("Expected at least one human turn and an assistant target")

    markers = 0
    for index in human_turns:
        turn = turns[index]
        value = turn["value"]
        count = value.count(IMAGE_MARKER)
        if count:
            if markers:
                turn["value"] = value.replace(IMAGE_MARKER, "")
            else:
                before, marker, after = value.partition(IMAGE_MARKER)
                turn["value"] = before + marker + after.replace(IMAGE_MARKER, "")
            markers += count
    if not markers:
        first = turns[human_turns[0]]
        first["value"] = IMAGE_MARKER + "\n" + first["value"]
    return turns, markers


def write_manifest(rows, output):
    counts = Counter()
    by_source = Counter()
    references = set()
    max_text_bytes = 0
    errors = []
    with output.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            try:
                images = images_in(row)
                references.update(images)
                if row.get("video"):
                    counts["video"] += 1
                elif not images:
                    counts["text_only"] += 1
                elif len(images) > 1:
                    counts["multi_image"] += 1
                else:
                    turns, markers = normalize_single_image(row["conversations"])
                    source_id = row["id"]
                    if not isinstance(source_id, (int, str)) or isinstance(source_id, bool):
                        raise ValueError("Expected a string or numeric source ID")
                    text_bytes = sum(len(turn["value"].encode("utf-8")) for turn in turns)
                    normalized = {
                        "id": str(index), "source_id": str(source_id),
                        "image": images[0], "conversations": turns,
                    }
                    line = json.dumps(normalized, ensure_ascii=False, separators=(",", ":"))
                    handle.write(line + "\n")
                    counts["single_image"] += 1
                    if markers == 0:
                        counts["image_marker_inserted"] += 1
                    elif markers > 1:
                        counts["repeated_image_markers_consolidated"] += 1
                    by_source[images[0].split("/", 1)[0]] += 1
                    max_text_bytes = max(max_text_bytes, text_bytes)
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                counts["malformed"] += 1
                if len(errors) < 30:
                    errors.append({"source_row": index, "error": str(error)})
    return references, counts, by_source, max_text_bytes, errors


def validate_images(image_root, paths, expected_hashes, workers):
    def check(name):
        try:
            path = inside(image_root, name)
            if expected_hashes is None:
                with Image.open(path) as image:
                    image.load()
                    image.convert("RGB").load()
            else:
                if name not in expected_hashes:
                    return name, "untracked", "Image is absent from locked archive receipts"
                content = path.read_bytes()
                if hashlib.sha256(content).hexdigest() != expected_hashes[name]:
                    return name, "hash_mismatch", "Image differs from the extracted member"
                with Image.open(io.BytesIO(content)) as image:
                    image.load()
                    image.convert("RGB").load()
        except FileNotFoundError as error:
            return name, "missing", str(error)
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            return name, "decode_error", str(error)
        return name, "passed", None

    counts = Counter()
    errors = []
    names = sorted(paths)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(names), 1024):
            for name, result, detail in pool.map(check, names[start:start + 1024]):
                counts[result] += 1
                if result != "passed" and len(errors) < 50:
                    errors.append({"path": name, "status": result, "error": detail})
    return counts, errors


def accept(root, annotation, annotation_entry, image_root, hashes, source_rows,
           min_single_image_rows, workers, source, *, expected_counts=None,
           expected_image_counts=None, reuse_evidence=None):
    with annotation.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or len(rows) != source_rows:
        raise ValueError(f"Expected exactly {source_rows} rows in a JSON array")
    manifest = root / "train.jsonl"
    pending = manifest.with_suffix(".jsonl.part")
    images, counts, by_source, max_text_bytes, row_errors = write_manifest(rows, pending)
    del rows
    images_by_source = Counter(name.split("/", 1)[0] for name in images)
    source_counts_match = all(counts[key] == count for key, count in (expected_counts or {}).items())
    image_counts_match = expected_image_counts is None or images_by_source == expected_image_counts
    image_counts = Counter()
    image_errors = []
    if source_counts_match and image_counts_match:
        image_counts, image_errors = validate_images(image_root, images, hashes, workers)
    passed = (
        not counts["malformed"]
        and counts["single_image"] >= min_single_image_rows
        and source_counts_match
        and image_counts_match
        and image_counts["passed"] == len(images)
    )
    report = {
        "status": "passed" if passed else "failed",
        "source": source,
        "data_lock_sha256": sha256(LOCK_PATH),
        "annotation_path": str(annotation),
        "annotation_sha256": annotation_entry["sha256"],
        "image_root": str(image_root),
        "source_rows": source_rows,
        "minimum_single_image_rows": min_single_image_rows,
        "row_counts": {key: counts[key] for key in (
            "single_image", "text_only", "multi_image", "video", "malformed",
            "image_marker_inserted", "repeated_image_markers_consolidated",
        )},
        "single_image_rows_by_source": dict(by_source),
        "unique_images_by_source": dict(images_by_source),
        "max_text_utf8_bytes_per_single_image_row": max_text_bytes,
        "unique_referenced_images": len(images),
        "image_checks_performed": source_counts_match and image_counts_match,
        "image_checks": {key: image_counts[key] for key in (
            "passed", "missing", "decode_error", "untracked", "hash_mismatch",
        )},
        "row_error_examples": row_errors,
        "image_error_examples": image_errors,
    }
    if expected_counts is not None:
        report["expected_row_counts"] = expected_counts
        report["expected_unique_images_by_source"] = expected_image_counts
        report["matches_expected_row_counts"] = source_counts_match
        report["matches_expected_unique_images_by_source"] = image_counts_match
        report["e007_reuse_evidence_sha256"] = reuse_evidence
    if passed:
        report["manifest_path"] = str(manifest)
        report["manifest_sha256"] = sha256(pending)
        pending.replace(manifest)
    atomic_json(root / "acceptance.json", report)
    if not passed:
        raise SystemExit(f"Data acceptance failed: {root / 'acceptance.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stage-primary", "verify-primary", "verify-e007-665k"))
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--hf-endpoint", default="https://hf-mirror.com")
    parser.add_argument("--e007-root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if (args.mode == "verify-e007-665k") != (args.e007_root is not None):
        parser.error("--e007-root is required only with verify-e007-665k")

    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    root = args.data_root.expanduser().resolve()
    image_root = None
    if args.e007_root is not None:
        image_root = args.e007_root.expanduser().resolve(strict=True)
        if root == image_root or image_root in root.parents:
            parser.error("--data-root must be outside the reused E007 directory")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (root / "acceptance.json").unlink(missing_ok=True)

        if args.mode == "verify-e007-665k":
            fallback = lock["fallback_e007_665k"]
            source = fallback["annotation_source"]
            evidence_root = image_root / ".e007-download"
            evidence = {
                name: sha256(evidence_root / name) for name in fallback["e007_reuse_evidence"]
            }
            annotation = image_root / source["file"]["path"]
            verify_file(annotation, source["file"])
            accept(
                root, annotation, source["file"], image_root, None,
                source["expected_source_rows"], source["expected_row_counts"]["single_image"],
                args.workers, "fallback_e007_665k",
                expected_counts=source["expected_row_counts"],
                expected_image_counts=fallback["expected_e007_unique_images_by_source"],
                reuse_evidence=evidence,
            )
        else:
            source = lock["primary"]
            endpoint = args.hf_endpoint if args.mode == "stage-primary" else None
            annotation, image_root, hashes = primary_paths(root, source, endpoint)
            accept(
                root, annotation, source["annotation"], image_root, hashes,
                source["expected_source_rows"], source["min_single_image_rows"],
                args.workers, "primary",
            )


if __name__ == "__main__":
    main()
