"""Verify the frozen roles, group isolation and mask/geometry inputs from their source bytes.

Run for test only after the dataset's calibration has been accepted. The original
manifest remains the sole source for selection, cutoffs and scoring.
"""
import argparse
from collections import Counter, defaultdict
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from protocol import DATASETS, hashfile, jobs, require, sha


def check_mask(row):
    w, h = row["size"]
    if not row["mask_path"]:
        require(not row["gold"] and row["annotation_sha256"] == sha(f"zero:{w}:{h}".encode()),
                "missing positive mask or changed zero declaration")
        return
    raw = Path(row["mask_path"]).read_bytes()
    require(sha(raw) == row["annotation_sha256"], "mask bytes")
    with Image.open(io.BytesIO(raw)) as im:
        pixels = np.asarray(im.convert("RGB") if im.mode == "P" else im)
        if pixels.ndim == 3:
            pixels = pixels[:, :, :3].max(axis=2)
        mask = pixels > 0
    area = int(mask.sum())
    require(mask.shape == (h, w) and bool(area) == row["gold"], "mask label or size")
    if area:
        require(area == row["area"] and row["micro"] == (area/(w*h) < .0025), "defect size")
        # The frozen target used INTER_AREA. The component maps were constructed
        # independently with fractional native pixel boundaries in E003.
        weights = np.zeros(576)
        for part in row["components"]:
            indices, values = part["grid"]
            require(len(set(indices)) == len(indices) and
                    abs(sum(values) - part["xywh_area"][4]) < .001, "component area")
            weights[indices] += values
        indices, values = row["target"]
        raster = np.zeros(576)
        raster[indices] = values
        require(abs(weights.sum() - area) < .001 and np.allclose(weights, raster, rtol=.001, atol=.001),
                "component projection inconsistency")
        return (set(indices) != set(np.flatnonzero(weights)),
                float(np.abs(weights - raster).sum()/area))


def verify(ds, role):
    banks, query = jobs(ds, "cal" if role == "bank" else role)
    rows = [x for bank in banks.values() for x in bank] if role == "bank" else query
    groups, pixels = defaultdict(set), defaultdict(set)
    counts = Counter()
    support_changes = 0
    max_l1 = 0.
    keys = []
    private = []
    for s in rows:
        category = s["category"]
        groups[category].add(s["group_id"])
        pixels[category].add(s["pixel_sha"])
        counts[category] += 1
        err = check_mask(s)
        if err:
            support_changes += int(err[0])
            max_l1 = max(max_l1, err[1])
        keys.append([s[k] for k in ("id", "group_id", "sha256", "annotation_sha256")])
        private.append(dict(role=role, dataset=ds, id=s["id"], group=s["group_id"],
                            category=category, pixel=s["pixel_sha"], image=s["sha256"],
                            mask=s["annotation_sha256"]))
    return private, dict(dataset=ds, role=role, images=len(rows), groups=sum(map(len, groups.values())),
            distinct_pixel_hashes=sum(map(len, pixels.values())), files_with_mask=sum(bool(s["mask_path"]) for s in rows),
            positive=sum(s["gold"] for s in rows), micro=sum(bool(s.get("micro")) for s in rows),
            support_disagreements=support_changes, max_area_l1=max_l1,
            identity_sha256=sha(json.dumps(keys, separators=(",", ":")).encode()), categories=dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cal-run", type=Path, help="Supply the validated cal Run for test roles")
    args = parser.parse_args()
    require(Path(os.environ["R"]).resolve() in args.out.resolve().parents, "private outputs only")
    ds = args.dataset
    roles = ["bank", "cal"] + (["dev"] if ds == "KSDD2" else [])
    if args.cal_run:
        gate = json.loads((args.cal_run / "validated.json").read_bytes())
        require(gate["dataset"] == ds and gate["phase"] == "cal" and
                gate["result_sha256"] == hashfile(args.cal_run / "result.json"), "bad gate")
        roles += ["test"]
    data, summary = [], []
    for role in roles:
        rows, record = verify(ds, role)
        data.extend(rows)
        summary.append(record)
    for key in ("id", "group", "pixel", "image"):
        lookup = {}
        for r in data:
            require(lookup.setdefault(r[key], r["role"]) == r["role"], f"{key} crosses roles")
    args.out.mkdir(parents=True)
    for filename, content in (("roles.json", data), ("audit.json", summary)):
        with (args.out / filename).open("x") as f:
            json.dump(content, f, sort_keys=True, allow_nan=False)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
