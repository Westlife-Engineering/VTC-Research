"""Find exact decoded RGB matches between the accepted training manifest and four calibration splits."""
import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import json
from pathlib import Path
import struct

from PIL import Image
import pyarrow.parquet as pq

from evaluation_inputs import source_groups


def pixel_hash(source):
    with Image.open(source) as image:
        rgb = image.convert("RGB")
        digest = hashlib.sha256(struct.pack(">QQ", rgb.width, rgb.height))
        digest.update(rgb.tobytes())
        return digest.hexdigest()


def audit(manifest, image_root, eval_root):
    lock = json.loads(Path(__file__).with_name("assets.lock.json").read_text())
    acceptance = json.loads((manifest.parent / "acceptance.json").read_text())
    if (acceptance["status"] != "passed" or acceptance["source"] != "primary"
            or Path(acceptance["image_root"]).resolve() != image_root.resolve()):
        raise ValueError("Expected an accepted primary training image root")
    lookup = defaultdict(list)
    totals = {}
    for task, shards in lock["evaluation_shards"].items():
        groups = source_groups(task, eval_root)
        row_id = 0
        for shard in sorted(shards, key=lambda item: item["path"]):
            for batch in pq.ParquetFile(eval_root / shard["path"]).iter_batches(columns=["image"], batch_size=8):
                for row in batch.to_pylist():
                    key = pixel_hash(BytesIO(row["image"]["bytes"]))
                    lookup[key].append((task, row_id, groups[row_id]))
                    row_id += 1
        if row_id != len(groups):
            raise ValueError(f"Calibration split alignment failed for {task}")
        totals[task] = row_id
    manifest_hash = hashlib.sha256()
    root = image_root.resolve()
    seen = set()
    matches = []
    with manifest.open("rb") as stream:
        for line in stream:
            manifest_hash.update(line)
            row = json.loads(line)
            name = row["image"]
            if name in seen:
                continue
            seen.add(name)
            path = (root / name).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Path outside accepted training images: {name}")
            hits = lookup.get(pixel_hash(path), [])
            matches.extend(dict(task=task, doc_id=index, group=group, training_image=name,
                                training_source_id=row["source_id"]) for task, index, group in hits)
    if manifest_hash.hexdigest() != acceptance["manifest_sha256"]:
        raise ValueError("Training manifest hash failed")
    return dict(manifest_sha256=manifest_hash.hexdigest(), unique_training_images=len(seen),
                calibration_rows=totals, exact_rgb_matches=matches,
                method="RGB dimensions and bytes; recodes and source-ID aliases require a separate review")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "image_root", "eval_root", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    result = audit(args.manifest, args.image_root, args.eval_root)
    with args.output.open("x") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
