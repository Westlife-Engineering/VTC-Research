"""Freeze the stratified RefCOCO UNC-val image sample and build its offline task input.

Reads only the fixed dataset parquet shards (never a model prediction), so the sampling
rules, quotas and expression lists exist before any prediction file is opened.
"""

import hashlib
import io
import json
import math
import platform
import random
import re
import sys
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

EXP = Path(__file__).resolve().parent.parent
RUNS = Path.home() / "vtc-runs/other-algorithms-baselines"
INPUTS = Path.home() / "vtc-runs/fourier-llava/refcoco-val-v1/inputs"
DEST = RUNS / "diag-inputs/refcoco"
RECORD = EXP / "diagnostics/records/refcoco-sample.json"
NATIVE = Path.home() / "vtc-envs/fourier-llava/env/lib/python3.10/site-packages/lmms_eval/tasks/refcoco"

# Verified UNC membership from replay_refcoco_audit.py (BENCHMARK-AUDIT-GPU39.md §3):
# chunks 000-014 in full plus chunk 015 documents with idx < 205.
UNC_FULL = [f"{i:03d}" for i in range(15)]
UNC_PARTIAL = ("015", 205)
UNC_SHA = "03e4249cbdc63ecff7961bfed4a6789963322bea6649eb9c10fbf696d8280508"
UNC_EXPRESSIONS = 10834
IMAGES = 128
SEED = 20261206
STRATA = ("landscape", "portrait", "square")
REPLAY_IMAGES_PER_STRATUM = 3
TASK = "refcoco_val_diag_unc128"
DATA_REV = "a5dff0b3194715fda69b2d6a0d2aaafb41eaa407"
LMMS = "9a895c4424b71c65745cf260c6a6b25b25c3e428"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stratum_of(width, height):
    return "landscape" if width > height else "portrait" if width < height else "square"


def unc_documents():
    """Every standard UNC val expression with its chunk, doc id, image id and original size."""
    docs, tables = [], {}
    for key in UNC_FULL + [UNC_PARTIAL[0]]:
        limit = UNC_PARTIAL[1] if key == UNC_PARTIAL[0] else math.inf
        table = tables[key] = pq.read_table(INPUTS / key / "raw.parquet")
        columns = table.select(["question_id", "image", "file_name", "answer", "bbox"]).to_pylist()
        sizes, idx = {}, 0
        for row_id, row in enumerate(columns):
            if idx >= limit:
                break
            if idx + len(row["answer"]) > limit:
                raise ValueError(f"chunk {key} row {row_id} straddles the UNC boundary")
            image = row["image"]
            if image["path"] not in sizes:
                with Image.open(io.BytesIO(image["bytes"])) as handle:
                    size = handle.size
                sizes[image["path"]] = (size, len(image["bytes"]))
            (width, height), length = sizes[image["path"]]
            if length != len(image["bytes"]):
                raise ValueError(f"Image bytes differ between targets: {image['path']}")
            image_id = int(re.search(r"(\d+)\.jpg$", image["path"]).group(1))
            for expression in row["answer"]:
                docs.append(dict(chunk=key, doc_id=idx, row=row_id, image_id=image_id, image=image["path"],
                                 width=width, height=height, stratum=stratum_of(width, height),
                                 ann_id=row["question_id"], expression=expression, bbox_raw=row["bbox"],
                                 target_file=row["file_name"]))
                idx += 1
        if key == UNC_PARTIAL[0] and idx != UNC_PARTIAL[1]:
            raise ValueError(f"chunk {key}: {idx} UNC expressions, expected {UNC_PARTIAL[1]}")
    if len(docs) != UNC_EXPRESSIONS:
        raise ValueError(f"UNC population is {len(docs)} expressions, expected {UNC_EXPRESSIONS}")
    payload = json.dumps(sorted((d["ann_id"], d["expression"]) for d in docs), ensure_ascii=True,
                         separators=(",", ":")).encode()
    if hashlib.sha256(payload).hexdigest() != UNC_SHA:
        raise ValueError("UNC membership differs from the verified public annotations")
    return docs, tables


def quotas(counts):
    total = sum(counts.values())
    exact = {s: IMAGES * counts[s] / total for s in STRATA}
    seats = {s: math.floor(exact[s]) for s in STRATA}
    order = sorted(STRATA, key=lambda s: (-(exact[s] - seats[s]), -counts[s], STRATA.index(s)))
    for s in order[:IMAGES - sum(seats.values())]:
        seats[s] += 1
    return {s: dict(images=counts[s], exact=exact[s], floor=math.floor(exact[s]),
                    fraction=exact[s] - math.floor(exact[s]), quota=seats[s]) for s in STRATA}


def main():
    if RECORD.exists():
        raise SystemExit(f"Refusing to overwrite the frozen sample {RECORD}")
    docs, tables = unc_documents()
    images = {}
    for d in docs:
        images.setdefault(d["image_id"], d)
    counts = {s: sum(1 for d in images.values() if d["stratum"] == s) for s in STRATA}
    seats = quotas(counts)
    rng = random.Random(SEED)
    drawn = {}
    for s in STRATA:
        ids = sorted(i for i, d in images.items() if d["stratum"] == s)
        picked = rng.sample(ids, seats[s]["quota"])
        if len(set(picked)) != seats[s]["quota"] or not set(picked) <= set(ids):
            raise ValueError("Sampling drew outside the stratum or with replacement")
        for position, i in enumerate(picked):
            drawn[i] = dict(image_id=i, stratum=s, width=images[i]["width"], height=images[i]["height"],
                            image=images[i]["image"], draw_position=position,
                            replay=position < REPLAY_IMAGES_PER_STRATUM)
    rows = [d for d in docs if d["image_id"] in drawn]
    for j, d in enumerate(rows):
        d["subset_id"] = j
        d["replay"] = drawn[d["image_id"]]["replay"]
    pieces = []
    for key in UNC_FULL + [UNC_PARTIAL[0]]:
        source_rows = sorted({d["row"] for d in rows if d["chunk"] == key})
        if source_rows:
            pieces.append(tables[key].take(source_rows))
    table = pa.concat_tables(pieces)
    if table.num_rows != len({(d["chunk"], d["row"]) for d in rows}):
        raise ValueError("Subset rows do not match the selected expressions")

    DEST.mkdir(parents=True, exist_ok=True)
    parquet, yaml = DEST / "subset.parquet", DEST / "task.yaml"
    if parquet.exists() or yaml.exists():
        raise SystemExit(f"Refusing to overwrite {DEST}")
    pq.write_table(table, parquet)
    template = (NATIVE / "_default_template_bbox_rec_yaml").read_text()
    marker = "dataset_path: lmms-lab/RefCOCO"
    if template.count(marker) != 1:
        raise ValueError("Unexpected native RefCOCO template")
    source = f"dataset_path: parquet\ndataset_kwargs:\n  data_files:\n    val: {parquet}"
    (DEST / "utils_rec.py").unlink(missing_ok=True)
    (DEST / "utils_rec.py").symlink_to(NATIVE / "utils_rec.py")
    yaml.write_text(f"task: {TASK}\ntest_split: val\n" + template.replace(marker, source))
    manifest = dict(
        created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), python=platform.python_version(),
        population=dict(expressions=len(docs), images=len(images), chunks_full=UNC_FULL,
                        chunk_partial=dict(key=UNC_PARTIAL[0], docs_below=UNC_PARTIAL[1]),
                        multiset_sha256=UNC_SHA, dataset_revision=DATA_REV, lmms_eval=LMMS),
        rules=dict(
            strata="original image size decoded from the dataset bytes: landscape W>H, portrait W<H, square W==H",
            quotas="floor(128 * stratum_images / all_images); leftover seats to the largest fractional remainder, "
                   "ties by more images then stratum order (landscape, portrait, square)",
            sampling=f"random.Random({SEED}); strata in fixed order (landscape, portrait, square); image IDs "
                     "sorted ascending in each stratum; rng.sample(ids, quota) without replacement",
            expressions="all standard UNC val expressions on the selected images, in (chunk, row, expression) order",
            replay=f"per stratum the first {REPLAY_IMAGES_PER_STRATUM} sampled images in draw order; "
                   "all their expressions are replayed with the original method",
        ),
        quotas=seats,
        images=[drawn[i] for i in sorted(drawn)],
        expressions=rows,
        files=dict(parquet=str(parquet), parquet_sha256=digest(parquet), rows=table.num_rows,
                   task_yaml=str(yaml), task_yaml_sha256=digest(yaml), task=TASK,
                   scorer_sha256=digest(NATIVE / "utils_rec.py"),
                   template_sha256=digest(NATIVE / "_default_template_bbox_rec_yaml")),
    )
    RECORD.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    (DEST / "manifest.json").write_text(RECORD.read_text())
    per = {s: dict(images=sum(1 for i in drawn if drawn[i]["stratum"] == s),
                   expressions=sum(1 for d in rows if d["stratum"] == s)) for s in STRATA}
    print(json.dumps(dict(images=len(drawn), expressions=len(rows),
                          replay_expressions=sum(d["replay"] for d in rows), strata=per, quotas=seats,
                          record=str(RECORD), record_sha256=digest(RECORD)), indent=1))


if __name__ == "__main__":
    sys.exit(main())
