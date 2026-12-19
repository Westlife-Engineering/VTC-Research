"""Small-scale measurement on a few images per product: library build time, per-stage seconds,
peak GPU memory, grid and budget. Writes R/pilot/<tag>.json and a job window for the ledger.

    python -m e007.pilot --gpu 0 --tag native --ds VisA,MVTec --cats capsules,pcb4,metal_nut,cable --per 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--tag", default="native")
    ap.add_argument("--ds", default="VisA,MVTec")
    ap.add_argument("--cats", default="")
    ap.add_argument("--per", type=int, default=4)
    ap.add_argument("--max-pixels", type=int, default=0, help="0 = no cap beyond the processor default")
    ap.add_argument("--cal", type=int, default=0, help="also time this many calibration images")
    args = ap.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES") or str(args.gpu)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import numpy as np
    import torch
    from . import bank as bankmod
    from .common import ARMS, DATASETS, R, code_hashes, git_head, load, log
    from .data import Dataset, budget, install_manifests
    from .score import process_image
    from .vision import Engine

    install_manifests()
    cfg = dict(resize=None, max_pixels=args.max_pixels or None, verify=True)
    job = R / "jobs" / f"pilot-{args.tag}-{int(time.time())}.json"
    job.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    engine = Engine()
    out = dict(tag=args.tag, gpu=args.gpu, config=cfg, code=code_hashes(), git=git_head(), started=started,
               backend=engine.backend, products=[])
    for name in [d for d in args.ds.split(",") if d in DATASETS]:
        data = Dataset(name)
        cats = [c for c in args.cats.split(",") if c] or data.cats
        for cat in cats:
            if cat not in data.cats:
                continue
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = time.perf_counter()
            folder = bankmod.build(engine, data, cat, cfg, dest=None if args.tag == "native" else R / "pilot" / args.tag / "banks" / f"{name}-{cat}")
            torch.cuda.synchronize()
            bank_seconds = time.perf_counter() - t
            bank_meta = load(folder / "bank.json")
            entry = dict(ds=name, cat=cat, cells=bank_meta["cells"], n=bank_meta["n"], k=budget(bank_meta["n"]),
                         references=bank_meta["references"], bank_seconds=bank_seconds,
                         bank_bytes=bank_meta["bytes"], bank_peak_allocated=torch.cuda.max_memory_allocated())
            b = bankmod.Bank(folder, engine.device)
            after_load = torch.cuda.memory_allocated()
            entry["bank_resident"] = after_load
            torch.cuda.reset_peak_memory_stats()
            rows = []
            mine = [s for s in data.cal if s["category"] == cat]
            picks = mine[: args.per] + (mine[args.per: args.per + args.cal] if args.cal else []) + \
                [s for s in data.test if s["category"] == cat][: args.per]
            t = time.perf_counter()
            for sample in picks:
                record, _ = process_image(engine, b, sample, cfg)
                rows.append(dict(id=record["id"], split=record["split"], n=record["n"], k=record["k"],
                                 text=record["text"], canvas=record["canvas"], seconds=record["seconds"],
                                 argmax=record["argmax"], sig=record["sig"]))
            torch.cuda.synchronize()
            entry.update(
                images=len(rows), seconds_per_image=(time.perf_counter() - t) / len(rows),
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                stage_mean={key: float(np.mean([r["seconds"][key] for r in rows])) for key in rows[0]["seconds"] if key != "readout"},
                readout_mean={arm: float(np.mean([r["seconds"]["readout"][arm] for r in rows])) for arm in ARMS},
            )
            entry["rows"] = rows
            out["products"].append(entry)
            log("pilot", name, cat, entry["cells"], "N", entry["n"], "k", entry["k"],
                f"bank {bank_seconds:.1f}s", f"{entry['seconds_per_image']:.2f} s/img",
                f"peak {entry['peak_allocated'] / 2**30:.2f} GiB",
                {k: round(v, 3) for k, v in entry["stage_mean"].items()},
                {k: round(v, 3) for k, v in entry["readout_mean"].items()})
            b.free()
            torch.cuda.empty_cache()
    out.update(ended=time.time(), images=sum(e["images"] for e in out["products"]))
    with job.open("w") as fp:
        json.dump(dict(kind="pilot", gpu=args.gpu, start=started, end=out["ended"], name=f"pilot-{args.tag}",
                       images=out["images"]), fp, sort_keys=True)
    target = R / "pilot" / f"{args.tag}-{int(started)}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, sort_keys=True, indent=1))
    log("pilot written", target)


if __name__ == "__main__":
    main()
