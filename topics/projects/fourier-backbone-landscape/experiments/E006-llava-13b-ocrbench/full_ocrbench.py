"""Extend E006 to full OCRBench using the accepted 250 predictions."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

from benchmark import CATEGORIES, HERE, MODELS, PAIR_FIELDS, SHARDS, WEIGHTS, manifest, score, task_for, write_json


def read(path):
    return json.loads(path.read_text())


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def freeze(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Frozen run input differs: {path}")
    else:
        write_json(path, value)


def require_parent_file(parent, record, filename):
    path = parent / filename
    matches = [item for item in record["evidence"] if urlsplit(item["uri"]).path == str(path)]
    if len(matches) != 1 or sha256(path) != matches[0]["sha256"]:
        raise ValueError(f"Parent evidence failed its recorded hash: {path}")
    return path


def prepare(root, parent):
    record = read(HERE / "results/runs" / f"{parent.name}.json")
    config = read(require_parent_file(parent, record, "config.json"))
    if record["status"] != "passed" or any(
        not record["acceptance"][stage]["passed"] for stage in ("smoke", "gqa", "ocrbench")
    ):
        raise ValueError("An accepted parent GQA and OCRBench slice are required")
    if config["models"] != WEIGHTS or config["evaluator"] != record["evaluator_revision"]:
        raise ValueError("Parent model or evaluator lock differs")
    parent_manifest = require_parent_file(parent, record, "ocrbench-samples.json")
    parent_pairs = require_parent_file(parent, record, "ocrbench-ocrbench-paired.jsonl")
    all_rows = manifest("ocrbench", task_for("ocrbench"), full_ocrbench=True)
    covered = [row for row in all_rows if row["category"] in CATEGORIES]
    remainder = [row for row in all_rows if row["category"] not in CATEGORIES]
    if covered != read(parent_manifest) or len(covered) != 250 or len(remainder) != 750:
        raise ValueError("Full OCRBench split differs from the parent protocol")
    if [json.loads(line)["doc_id"] for line in parent_pairs.read_text().splitlines()] != [
        row["doc_id"] for row in covered
    ]:
        raise ValueError("Parent predictions do not cover the frozen original IDs")
    freeze(root / "full-samples.json", all_rows)
    freeze(root / "ocrbench-samples.json", remainder)
    config.update(run_id=root.name, parent_run_id=parent.name, parent_evidence=str(parent),
                  parent_pair_sha256=sha256(parent_pairs), shards={"ocrbench": SHARDS["ocrbench"]},
                  samples={"ocrbench": sha256(root / "ocrbench-samples.json"),
                           "ocrbench_full": sha256(root / "full-samples.json")})
    freeze(root / "config.json", config)
    print(f"OCRBench v1 test: {len(covered)} inherited, {len(remainder)} queued")
    print(dict(Counter(row["category"] for row in remainder)))


def read_pairs(path, expected_ids):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    if [row["doc_id"] for row in rows] != expected_ids:
        raise ValueError(f"Unexpected paired coverage or order: {path}")
    return rows


def merge(root, parent):
    config = read(root / "config.json")
    if config["parent_run_id"] != parent.name or config["parent_evidence"] != str(parent):
        raise ValueError("The requested parent differs from the resolved run configuration")
    parent_pairs = parent / "ocrbench-ocrbench-paired.jsonl"
    if sha256(parent_pairs) != config["parent_pair_sha256"]:
        raise ValueError("Accepted parent predictions changed")
    accepted = read(root / "ocrbench-acceptance.json")
    if not accepted["passed"]:
        raise ValueError("The 750-question extension must pass acceptance first")
    if any(sha256(path) != config["samples"][key] for key, path in (
        ("ocrbench", root / "ocrbench-samples.json"),
        ("ocrbench_full", root / "full-samples.json"),
    )):
        raise ValueError("Frozen sample manifests changed")

    name = "ocrbench"
    task = task_for(name)
    rows = manifest(name, task, full_ocrbench=True)
    if rows != read(root / "full-samples.json"):
        raise ValueError("Full OCRBench manifest differs from the pinned dataset")
    inherited = [row["doc_id"] for row in rows if row["category"] in CATEGORIES]
    new = [row["doc_id"] for row in rows if row["category"] not in CATEGORIES]
    original = read_pairs(parent_pairs, inherited)
    extension = read_pairs(root / "ocrbench-ocrbench-paired.jsonl", new)
    combined = sorted(original + extension, key=lambda row: row["doc_id"])
    if [row["doc_id"] for row in combined] != list(range(1000)):
        raise ValueError("Full OCRBench IDs contain gaps or duplicates")

    docs = task.eval_docs_no_media
    media = task.test_docs()
    counts = {"all": Counter()}
    for row, pair in zip(rows, combined, strict=True):
        i = row["doc_id"]
        a, b = (pair[arm] for arm in MODELS)
        image, = task.doc_to_visual(media[i])
        source_rgb = hashlib.sha256(image.tobytes()).hexdigest()
        for sample, tokens in ((a, 576), (b, 144)):
            if (any(sample[key] != value for key, value in row.items())
                    or sample["score"] != score(task, name, docs[i], sample["filtered"])
                    or sample["source_rgb"] != source_rgb or tuple(sample["size"]) != image.size
                    or (sample["vit"], sample["projected"]) != (576, tokens)):
                raise ValueError(f"Full OCRBench input or score differs for doc {i}")
        if any(a[key] != b[key] for key in (*PAIR_FIELDS, "input", "target")):
            raise ValueError(f"Paired inputs differ for OCRBench doc {i}")
        for category in ("all", row["category"]):
            counts.setdefault(category, Counter()).update(
                n=1, vanilla=a["score"], f144=b["score"],
                right_to_wrong=int(a["score"] > b["score"]), wrong_to_right=int(a["score"] < b["score"]),
                empty_vanilla=int(not a["answer"].strip()), empty_f144=int(not b["answer"].strip()),
            )
    if len(counts) != 11 or sum(counts[k]["n"] for k in counts if k != "all") != 1000:
        raise ValueError("Full OCRBench requires ten complete categories")
    for category, values in accepted[name].items():
        if counts[category] != Counter(values):
            raise ValueError(f"The accepted extension summary differs for {category}")

    path = root / "ocrbench-full-paired.jsonl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for row in combined:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
    with (root / "ocrbench-full-strata.csv").open("w", newline="") as stream:
        columns = ("category", "n", "vanilla", "f144", "right_to_wrong", "wrong_to_right",
                   "empty_vanilla", "empty_f144", "delta_correct", "delta_pp")
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for category, values in counts.items():
            delta = values["f144"] - values["vanilla"]
            writer.writerow(dict(values, category=category, delta_correct=delta, delta_pp=100 * delta / values["n"]))
    write_json(root / "ocrbench-full-acceptance.json", dict(
        passed=True, parent_run_id=parent.name, inherited_questions=len(inherited), inferred_questions=len(new),
        ocrbench=counts,
    ))
    print(json.dumps(counts, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    action = merge if args.merge else prepare
    action(args.root, args.parent)
