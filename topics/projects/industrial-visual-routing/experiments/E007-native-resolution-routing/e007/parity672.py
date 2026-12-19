"""Reproduce E006 at 672 x 672 on a few images per product and compare with its archived records.

Checked per image, against read-only E006 archives:
  * the five cached maps (A0, block 8/16/24, AP192) of adaptive/maps/<phase>-<ds>/input.npy;
  * pick orders of ST, AN, AP192, A5_side_3, A5_side_5 in the same folder's order.npy;
  * pick orders and Yes/No log-probabilities of the four X_* endpoints in the F155 receipts.

    python -m e007.parity672 --gpu 0 --per 3 --ds VisA,MVTec --cats candle,pcb3,toothbrush,zipper
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--per", type=int, default=3)
    ap.add_argument("--ds", default="VisA,MVTec")
    ap.add_argument("--cats", default="")
    ap.add_argument("--tag", default="library")
    args = ap.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES") or str(args.gpu)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    import torch
    from . import bank as bankmod
    from .common import E006_ARCHIVE, R, TOPIC_E6, log
    from .data import Dataset, check_image, install_manifests
    from .score import process_image
    from .vision import Engine

    install_manifests()
    XA = E006_ARCHIVE / "extension/adaptive"
    rows = list(csv.DictReader((TOPIC_E6 / "matrix.csv").open(newline="", encoding="utf-8")))
    rows += list(csv.DictReader((TOPIC_E6 / "industrial.csv").open(newline="", encoding="utf-8")))
    names = [r["id"] for r in rows]
    hosts = names[1:59] + ["DINO192", "PC_MAP_1", "PC_MAP_5"]
    cfg = dict(resize=(672, 672), max_pixels=None, verify=True)
    started = time.time()
    engine = Engine()
    report = dict(config=cfg, started=started, products=[], checks=0, mismatches=[])
    for name in [d for d in args.ds.split(",") if d]:
        data = Dataset(name)
        run = {ph: E006_ARCHIVE / "runs" / (E006_ARCHIVE / "control" / f"extra-{ph}-{name}-id").read_text().strip()
               for ph in ("cal", "test")}
        index = {ph: json.load((run[ph] / "index.json").open()) for ph in run}
        for cat in [c for c in args.cats.split(",") if c] or data.cats:
            if cat not in data.cats:
                continue
            folder = bankmod.build(engine, data, cat, cfg, dest=R / "parity672" / "library" / f"{name}-{cat}")
            b = bankmod.Bank(folder, engine.device)
            entry = dict(ds=name, cat=cat, images=0, map_equal=0, order_equal=0, score_maxdiff=0.0)
            for ph in ("cal", "test"):
                maps = np.load(XA / "maps" / f"{ph}-{name}" / "input.npy", mmap_mode="r")
                orders = np.load(XA / "maps" / f"{ph}-{name}" / "order.npy", mmap_mode="r")
                cohort = getattr(data, ph)
                for row_index, sample in enumerate(cohort):
                    if sample["category"] != cat:
                        continue
                    if sum(1 for j in range(row_index) if cohort[j]["category"] == cat) >= args.per:
                        break
                    record, mine = process_image(engine, b, sample, cfg)
                    image = check_image(sample)
                    prep = engine.prepare(sample, image, resize=(672, 672), verify=True)
                    image.close()
                    feat = b.features(prep)
                    mine_maps = np.stack([feat["a0"].cpu().numpy(), feat["layer"][8].cpu().numpy(),
                                          feat["layer"][16].cpu().numpy(), feat["layer"][24].cpu().numpy(),
                                          (feat["layer"][16] * (np.float32(0.5) + np.float32(0.5) * feat["reference16"])).cpu().numpy()])
                    assert np.array_equal(mine_maps[:4].astype(np.float32), mine_maps[:4])
                    old = np.asarray(maps[row_index])
                    same = np.array_equal(mine_maps, old)
                    entry["map_equal"] += int(same)
                    report["checks"] += 1
                    if not same:
                        entry.setdefault("map_maxdiff", []).append(float(np.abs(mine_maps - old).max()))
                    for arm in ("ST", "AN", "AP192", "A5_side_3", "A5_side_5"):
                        ok = np.array_equal(mine[arm].astype(np.int16), np.asarray(orders[row_index, hosts.index(arm)]))
                        entry["order_equal"] += int(ok)
                        report["checks"] += 1
                        if not ok:
                            report["mismatches"].append(dict(ds=name, cat=cat, phase=ph, id=sample["id"], what="order", arm=arm))
                    ref = index[ph].get(sample["id"])
                    if ref:
                        old_row = json.loads(gzip.decompress(Path(ref["path"]).read_bytes()))
                        for arm in ("X_RO_2_LR", "X_RO_2_FO", "X_OO_8_FR", "X_OO_8_FO"):
                            was = old_row["outputs"][arm]
                            ok = list(map(int, mine[arm])) == list(map(int, was["selection_order"]))
                            entry["order_equal"] += int(ok)
                            report["checks"] += 1
                            diff = max(abs(record["yes"][arm] - was["yes"]), abs(record["no"][arm] - was["no"]))
                            entry["score_maxdiff"] = max(entry["score_maxdiff"], diff)
                            if not ok:
                                report["mismatches"].append(dict(ds=name, cat=cat, phase=ph, id=sample["id"], what="X-order", arm=arm))
                    entry["images"] += 1
                    del prep, feat
            report["products"].append(entry)
            log("parity", entry)
            b.free()
            torch.cuda.empty_cache()
    report["ended"] = time.time()
    (R / "jobs").mkdir(parents=True, exist_ok=True)
    with (R / "jobs" / f"parity672-{args.tag}-{int(started)}.json").open("w") as fp:
        json.dump(dict(kind="parity672", gpu=args.gpu, start=started, end=report["ended"]), fp, sort_keys=True)
    (R / "parity672").mkdir(parents=True, exist_ok=True)
    (R / "parity672" / f"report-{args.tag}-{int(started)}.json").write_text(json.dumps(report, sort_keys=True, indent=1))
    log("parity report", json.dumps({k: v for k, v in report.items() if k != "mismatches"}), "mismatches", len(report["mismatches"]))


if __name__ == "__main__":
    main()
