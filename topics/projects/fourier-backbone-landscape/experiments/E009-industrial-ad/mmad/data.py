"""Freeze the corrected three-task MMAD cohort and reproduce its message and answer protocol."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import string
import subprocess
import sys
import tempfile
from datetime import datetime, timezone


HOME = Path.home()
DATASET = HOME / "vtc-assets/datasets/industrial/MMAD"
E001_REPO = HOME / "VTC-Research-efficient-industrial-vtc"
E001_RUN = HOME / "vtc-runs/efficient-industrial-vtc/mmad"
E001_COMMIT = "c44f9d0a329554699c62da10532c73555bbc0fcf"
E001_CODE = "topics/projects/efficient-industrial-vtc/experiments/E001-lightweight-routing/mmad"
MMAD_REVISION = "49db95b39b49acd344c7b915d0b422b09d303102"
DATA_REVISION = "13e5c0e403fb9c9a09babfab20027bc03736fb97"
ANNOTATION_SHA = "c219c6b0c8794c017519d398374b72522fe18649d0fbac1bc0c563501de08143"
E001_HASHES = {
    "manifest.jsonl": "7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b",
    "audit/asset_audit.json": "4f70813fd1f4639ccca238c3b13bf7e6c4ad6bbec6cf1cf709daef7e52a29623",
    "audit/image_inventory.jsonl": "2af14a8e4cbba4d6a4723ec67002193800e883fb63c85320bfa4be465db2debd",
}
TASKS = ("Anomaly Detection", "Defect Classification", "Defect Localization")
SOURCE_COUNTS = {
    "MVTec-AD": (1691, 1205, 1193),
    "MVTec-LOCO": (1565, 982, 982),
    "VisA": (2141, 1190, 1197),
    "GoodsAD": (2900, 1311, 1506),
}
SOURCES = tuple(SOURCE_COUNTS)

INSTRUCTION = (
    "\nYou are an industrial inspector who checks products by images. "
    "You should judge whether there is a defect in the query image and answer the questions about it."
    "\nAnswer with the option's letter from the given choices directly.\n"
)
ANSWER_INSTRUCTION = "Answer with the option's letter from the given choices directly! "
REFERENCE_INSTRUCTION = (
    "Following is/are 1 image of normal sample, which can be used as a template "
    "to compare the image being queried."
)
QUERY_INSTRUCTION = "Following is the query image: "
QUESTION_INSTRUCTION = "Following is the question list: "
LETTERS = re.compile(r"\b([A-E])\b")


def messages(with_ref, reference, query, prompt):
    """Return one independent user turn in E001 order, removing only the reference pair for Z."""
    content = [{"type": "text", "text": INSTRUCTION},
               {"type": "text", "text": ANSWER_INSTRUCTION}]
    if with_ref:
        if reference is None:
            raise ValueError("O and C require a normal reference")
        content += [{"type": "text", "text": REFERENCE_INSTRUCTION},
                    {"type": "image", "image": reference}]
    content += [{"type": "text", "text": QUERY_INSTRUCTION}, {"type": "image", "image": query},
                {"type": "text", "text": QUESTION_INSTRUCTION}, {"type": "text", "text": prompt}]
    return [{"role": "user", "content": content}]


def parse(raw_response, options):
    """Use the last standalone capital A–E only if it is an offered option."""
    matches = LETTERS.findall(raw_response) if raw_response is not None else []
    offered = string.ascii_uppercase[:len(options)]
    return matches[-1] if matches and matches[-1] in offered else None


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _rows(raw, unique_object):
    return [json.loads(line, object_pairs_hook=unique_object) for line in raw.splitlines()]


def _protocol(repo):
    """Read the E001 implementation from the synchronized GitHub commit for this preflight."""
    files = ("__init__.py", "manifest.py", "score.py")
    hashes = {}
    for name in files:
        committed = subprocess.check_output(["git", "-C", str(repo), "show",
                                             f"{E001_COMMIT}:{E001_CODE}/{name}"])
        if committed != (repo / E001_CODE / name).read_bytes():
            raise ValueError(f"Working E001 source differs from {E001_COMMIT}: {name}")
        hashes[name] = digest(committed)
    package_name = "_e009_verified_e001_mmad"
    spec = importlib.util.spec_from_file_location(package_name, repo / E001_CODE / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[package_name] = package
    spec.loader.exec_module(package)
    source = __import__(f"{package_name}.manifest", fromlist=["manifest"])
    scorer = __import__(f"{package_name}.score", fromlist=["score"])

    reference, query, prompt = object(), object(), "Synthetic question"
    with_reference = messages(True, reference, query, prompt)
    without = messages(False, reference, query, prompt)
    expected = package.build_messages(reference, query, prompt)
    if with_reference != expected or without[0]["content"] != (
        expected[0]["content"][:2] + expected[0]["content"][4:]
    ):
        raise ValueError("E009 message wrappers differ from the locked E001 protocol")
    for raw in (None, "A", " Answer B. ", "A. E!", "a", "A_b", "A and D"):
        for options in (["yes", "no"], ["one", "two", "three", "four"]):
            if parse(raw, options) != scorer.parse_fixed(raw, options):
                raise ValueError("E009 parser differs from the locked E001 parser")
    return source, hashes


def filter_questions(row):
    questions = []
    for index, question in enumerate(row["questions"], start=1):
        if question["id"] != f"{row['id']}#q{index:03d}":
            raise ValueError(f"Invalid original question order for {row['id']}")
        if question["original_task"] in TASKS:
            questions.append(question)
    return {**row, "questions": questions} if questions else None


def smoke_rows(rows, sources=SOURCES):
    """Take the first normal detection and first all-three abnormal image per source."""
    chosen = {}
    for row in rows:
        group = (row["source"], row["status"])
        required = {TASKS[0]} if row["status"] == "normal" else set(TASKS)
        if required <= {q["original_task"] for q in row["questions"]}:
            chosen.setdefault(group, row["id"])
    expected = {(source, status) for source in sources for status in ("normal", "abnormal")}
    if set(chosen) != expected:
        raise ValueError(f"Unexpected MMAD smoke strata: {sorted(set(chosen) ^ expected)}")
    ids = set(chosen.values())
    return [row for row in rows if row["id"] in ids]


def build_rows(annotations, original, inventory, dataset, source):
    images = dataset / "images"
    if list(annotations) != [row["id"] for row in original]:
        raise ValueError("Pinned E001 image identities or ordering differ from annotation")
    counts = Counter()
    extra_detection = 0
    rows = []
    selected_assets = {}
    for row in original:
        image_id = row["id"]
        annotation = annotations[image_id]
        ref = annotation["random_templates"][0]
        source.check_reference(image_id, ref)
        if row["reference_id"] != ref or row["questions"] != list(
            source.normalize_questions(image_id, annotation["conversation"])
        ):
            raise ValueError(f"Reference, original question, options or answer drift for {image_id}")
        selected = filter_questions(row)
        if selected is None:
            continue
        for rel, location, sha in (
            (image_id, row["image"], row["sha256"]),
            (ref, row["reference"], row["reference_sha256"]),
        ):
            path = images / rel
            if str(path) != location or images not in path.resolve().parents:
                raise ValueError(f"Unexpected image location: {location}")
            record = inventory[rel]
            stat = path.stat()
            if (sha, stat.st_size, stat.st_mtime_ns) != (
                record["sha256"], record["bytes"], record["mtime_ns"]
            ):
                raise ValueError(f"Image fingerprint metadata differs from E001: {rel}")
            selected_assets[rel] = record
        for question in selected["questions"]:
            task = question["original_task"]
            counts[row["source"], task] += 1
            extra_detection += (task == TASKS[0] and len(question["options"]) > 2)
        rows.append(selected)

    expected = {(name, task): total for name, totals in SOURCE_COUNTS.items()
                for task, total in zip(TASKS, totals, strict=True)}
    if dict(counts) != expected or extra_detection != 27:
        raise ValueError(f"MMAD filtered question counts differ from plan: {counts}, extra={extra_detection}")
    return rows, selected_assets


def _write_immutable(path, payload):
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Run artifact differs from the frozen file: {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-") as file:
        file.write(payload)
        file.flush()
        os.link(file.name, path)


def _json(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def _jsonl(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode()


def _verify_assets(dataset, inventory, source):
    for rel, row in inventory.items():
        sha, crc, size, mtime = source.file_fingerprint(dataset / "images" / rel)
        if (sha, f"{crc:08x}", size, mtime) != (
            row["sha256"], row["crc32"], row["bytes"], row["mtime_ns"]
        ):
            raise ValueError(f"Image bytes differ from verified release member: {rel}")
    return dict(files=len(inventory), bytes=sum(row["bytes"] for row in inventory.values()))


def _counts(rows):
    counts = {name: {} for name in SOURCES}
    for name in SOURCES:
        for status in ("normal", "abnormal"):
            questions = Counter(q["original_task"] for row in rows
                                if row["source"] == name and row["status"] == status
                                for q in row["questions"])
            counts[name][status] = {task: questions[task] for task in TASKS}
    return counts


def prepare(root, dataset=DATASET, e001_run=E001_RUN, repo=E001_REPO):
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    source, source_hashes = _protocol(repo)
    payloads = {name: (e001_run / name).read_bytes() for name in E001_HASHES}
    if {name: digest(raw) for name, raw in payloads.items()} != E001_HASHES:
        raise ValueError("E001 input file differs from the published evidence hash")
    audit = json.loads(payloads["audit/asset_audit.json"])
    if (
        audit["github_revision"] != MMAD_REVISION or audit["hf_revision"] != DATA_REVISION
        or audit["dataset_root"] != str(dataset) or audit["annotation_sha256"] != ANNOTATION_SHA
        or audit["inventory_sha256"] != E001_HASHES["audit/image_inventory.jsonl"]
        or audit["archives_sha256"] != source.ARCHIVE_HASHES
    ):
        raise ValueError("Pinned E001 release and archive audit disagree with MMAD input lock")
    annotations = source.load_annotation(dataset)
    inventory = {row["id"]: row for row in _rows(payloads["audit/image_inventory.jsonl"], source.unique_object)}
    if len(inventory) != audit["unique_files_hashed"]:
        raise ValueError("Pinned E001 inventory key count mismatch")
    original = _rows(payloads["manifest.jsonl"], source.unique_object)
    rows, assets = build_rows(annotations, original, inventory, dataset, source)
    smoke = smoke_rows(rows)
    manifests = {"manifest.jsonl": _jsonl(rows), "smoke.jsonl": _jsonl(smoke)}
    lock = dict(
        run_id=root.name, e001_commit=E001_COMMIT, e001_repository="https://github.com/Westlife-Engineering/VTC-Research",
        e001_code=E001_CODE, e001_code_sha256=source_hashes, e001_files_sha256=E001_HASHES,
        dataset_root=str(dataset), dataset_revision=DATA_REVISION, evaluator_revision=MMAD_REVISION,
        annotation_sha256=ANNOTATION_SHA, source_archives_sha256=audit["archives_sha256"],
        assets=len(assets), asset_bytes=sum(row["bytes"] for row in assets.values()),
        outputs_sha256={name: digest(value) for name, value in manifests.items()},
        tasks=list(TASKS), source_status_task_counts=_counts(rows),
        num_images=len(rows), num_questions=sum(len(row["questions"]) for row in rows),
        extra_detection_questions=27, ref_policy="random_templates[0]",
        original_annotation_path_conflicts=audit["anomaly_detection_label_conflicts_vs_official_path"],
        smoke_ids=[row["id"] for row in smoke], smoke_qids=[q["id"] for row in smoke for q in row["questions"]],
        smoke_policy="first normal with detection and first abnormal with all three tasks per source, in E001 order",
        prompt_policy="E001 wrapper, Z removes reference text and image; add_generation_prompt=True, add_vision_id=True",
        parser_policy="last standalone uppercase A–E, null unless offered by that question",
        prepare_code_sha256=digest(Path(__file__).read_bytes()),
    )
    _write_immutable(root / "data-lock.json", _json(lock))
    for name, payload in manifests.items():
        _write_immutable(root / name, payload)
    smoke_ids = {row[key] for row in smoke for key in ("id", "reference_id")}
    smoke_assets = _verify_assets(dataset, {key: assets[key] for key in sorted(smoke_ids)}, source)
    receipt = dict(lock_sha256=digest((root / "data-lock.json").read_bytes()),
                   command=[sys.executable, *sys.argv], code_sha256=lock["prepare_code_sha256"])
    if not (root / "smoke-data-receipt.json").exists():
        _write_immutable(root / "smoke-data-receipt.json",
                         _json(dict(receipt, verified=smoke_assets, utc=datetime.now(timezone.utc).isoformat())))
    print(f"Smoke assets verified ({len(smoke)} images, {len(lock['smoke_qids'])} questions). "
          f"Rehashing {len(assets)} filtered query and reference assets.", flush=True)
    verified = _verify_assets(dataset, assets, source)
    if not (root / "data-receipt.json").exists():
        _write_immutable(root / "data-receipt.json",
                         _json(dict(receipt, verified=verified, utc=datetime.now(timezone.utc).isoformat())))
    print(f"MMAD manifest sealed: {lock['num_images']} images, {lock['num_questions']} questions.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--e001-run", type=Path, default=E001_RUN)
    parser.add_argument("--e001-repo", type=Path, default=E001_REPO)
    args = parser.parse_args()
    prepare(args.run.resolve(), args.dataset.resolve(), args.e001_run.resolve(), args.e001_repo.resolve())


if __name__ == "__main__":
    main()
