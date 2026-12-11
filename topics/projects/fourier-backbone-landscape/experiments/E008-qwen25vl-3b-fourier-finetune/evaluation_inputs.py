"""Verify native task shards and record the ordered source-image groups for inference."""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq


def source_groups(task, root):
    lock = json.loads(Path(__file__).with_name("assets.lock.json").read_text())
    files = lock["evaluation_shards"][task]
    mount = (root / files[0]["path"]).parent
    expected = {Path(f["path"]).name for f in files}
    if {f.name for f in mount.glob("*.parquet")} != expected:
        raise ValueError(f"Expected only the frozen split shards in {mount}")
    columns = {"ocrbench": ["image"], "docvqa_val": ["ucsf_document_id", "ucsf_document_page_no"],
               "textvqa_val": ["image_id","question_id"], "mme": ["category","question_id"]}
    groups = []
    for item in sorted(files, key=lambda f: f["path"]):
        path = root / item["path"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != item["sha256"] or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Evaluation split hash mismatch: {path}")
        for batch in pq.ParquetFile(path).iter_batches(columns=columns[task], batch_size=16):
            for row in batch.to_pylist():
                if task == "ocrbench":
                    group = hashlib.sha256(row["image"]["bytes"]).hexdigest()
                elif task == "docvqa_val":
                    group = [row[key] for key in columns[task]]
                elif task == "mme":
                    group = [row["category"],row["question_id"]]
                else:
                    group = row["image_id"]
                groups.append(group)
    if len(groups) != lock["evaluation"][task][3]:
        raise ValueError(f"Wrong evaluation row count for {task}")
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        json.dump(source_groups(args.task, args.root), stream, ensure_ascii=False)
