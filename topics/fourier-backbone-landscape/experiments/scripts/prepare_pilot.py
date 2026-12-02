"""Build a fixed pilot of whole source groups from the revision-pinned Parquets."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import io
import json
import re
import sys

from PIL import Image
import pyarrow.parquet as pq

ROOT = Path("/home/zengzx/vtc-fourier-eval")
COLUMNS = {
    "DocVQA": ["questionId","ucsf_document_id"],
    "OCRBench": ["question","question_type","dataset","image"],
    "RefCOCO": ["file_name","question_id","answer"],
}

def identifiers(dataset, row):
    if dataset == "DocVQA":
        return str(row["ucsf_document_id"]), [str(row["questionId"])]
    if dataset == "RefCOCO":
        match = re.fullmatch(r"(COCO_train2014_[0-9]+)(?:_[0-9]+)?\.jpg", row["file_name"])
        assert match, row["file_name"]
        group = match[1] + ".jpg"
        return group, [[group,row["question_id"],i] for i in range(len(row["answer"]))]
    with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
        rgb = image.convert("RGB")
        digest = sha256(str(rgb.size).encode() + b"\0" + rgb.tobytes()).hexdigest()
    return digest, [[digest,row["dataset"],row["question_type"],row["question"]]]

def build(name):
    groups = defaultdict(list)
    for path in sorted((ROOT/"data"/name).rglob("*.parquet")):
        index = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8, columns=COLUMNS[name], use_threads=False):
            for row in batch.to_pylist():
                group, keys = identifiers(name,row)
                assert group and group != "None" and keys
                for key in keys:
                    groups[group].append(dict(group=group,key=key,shard=str(path.relative_to(ROOT)),row=index))
                index += 1
    chosen = []
    for group in sorted(groups,key=lambda k:sha256(("vtc-pilot-v1/"+name+"/"+k).encode()).digest()):
        if group == "COCO_train2014_000000580957.jpg" or len(chosen)+len(groups[group]) > 40:
            continue
        chosen.extend(groups[group])
        if len(chosen)==40:
            break
    assert 30 <= len(chosen) <= 40
    assert len({json.dumps(r["key"]) for r in chosen}) == len(chosen)
    for group in {r["group"] for r in chosen}:
        assert sum(r["group"]==group for r in chosen) == len(groups[group])
    return chosen

if __name__ == "__main__":
    result = {name:build(name) for name in COLUMNS}
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    for name, rows in result.items():
        print(name,len(rows),len({r["group"] for r in rows}))
