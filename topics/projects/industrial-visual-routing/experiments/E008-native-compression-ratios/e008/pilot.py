"""Small-scale check before the fleet: library rebuild, per-stage seconds at every fraction, peak
memory, and agreement with E007's committed answers at 1/3.

    python -m e008.pilot --gpu 0 --ds VisA,MVTec --cats capsules,cable --per 6
"""
from __future__ import annotations

import argparse
import csv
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
    ap.add_argument("--per", type=int, default=6)
    ap.add_argument("--extra", default="2,4,5,8,12", help="fractions besides 1/3")
    args = ap.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES") or str(args.gpu)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
    import numpy as np
    import torch
    from .common import (ARMS8, DATASETS, ENDPOINTS, E007, E007_RESULTS, PREFIX, R, code_hashes, core_hashes,
                         git_head, load, log)
    from e007 import bank as bankmod
    from e007.data import Dataset, install_manifests
    from e007.vision import Engine
    from .sweep import Library, core

    install_manifests()
    cfg = dict(resize=None, max_pixels=None, verify=True)
    ratios = (3,) + tuple(int(v) for v in args.extra.split(",") if v)
    stamp = int(time.time())
    job = R / "jobs" / f"pilot-{args.tag}-gpu{args.gpu}-{stamp}.json"  # one file per card: two pilots started together must not overwrite each other
    job.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    engine = Engine()
    out = dict(tag=args.tag, gpu=args.gpu, config=cfg, ratios=ratios, core=core_hashes(), code=code_hashes(),
               git=git_head(), started=started, backend=engine.backend, products=[])
    reference = {}
    for ds in DATASETS:
        with (E007_RESULTS / f"scores_{ds}.csv").open(newline="", encoding="utf-8") as fp:
            reference[ds] = {row["id"]: row for row in csv.DictReader(fp)}
    with (E007 / "runs/index.csv").open(newline="", encoding="utf-8") as fp:
        libraries = {f"{r['dataset']}-{r['product']}": r["library_sha256"] for r in csv.DictReader(fp) if r["library_sha256"]}
    for name in [d for d in args.ds.split(",") if d in DATASETS]:
        data = Dataset(name)
        for cat in [c for c in args.cats.split(",") if c] or data.cats:
            if cat not in data.cats:
                continue
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t = time.perf_counter()
            folder = bankmod.build(engine, data, cat, cfg)
            torch.cuda.synchronize()
            bank_seconds = time.perf_counter() - t
            meta = load(folder / "bank.json")
            b = Library(folder, engine.device)
            picks = [s for s in data.cal if s["category"] == cat][: args.per] + \
                    [s for s in data.test if s["category"] == cat][: args.per]
            t = time.perf_counter()
            records = [core(engine, b, s, cfg, ratios) for s in picks]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t
            mismatch = []
            for r in records:
                row = reference[name][r["id"]]
                for arm in ENDPOINTS:
                    got = r["ratios"]["3"][arm]
                    if got["yes"] - got["no"] != float(row[f"s_{arm}"]):
                        mismatch.append(f"{r['id']} s_{arm}")
                for key, value in r["sig"].items():
                    if value != float(row[f"sig_{key}"]):
                        mismatch.append(f"{r['id']} sig_{key}")
                for p in PREFIX:
                    if r["ratios"]["3"][f"x{p}"] != int(row[f"x{p}"]) or r["ratios"]["3"][f"x{p}_plain"] != int(row[f"x{p}_plain"]):
                        mismatch.append(f"{r['id']} x{p}")
            at = lambda d: [r["ratios"][str(d)] for r in records]
            entry = dict(
                ds=name, cat=cat, cells=meta["cells"], n=meta["n"], references=meta["references"],
                bank_seconds=bank_seconds, bank_bytes=meta["bytes"],
                same_library_as_e007=meta["sha256"] == libraries.get(f"{name}-{cat}"),
                images=len(records), seconds_per_image=elapsed / len(records),
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                stage={key: float(np.mean([r["seconds"][key] for r in records])) for key in records[0]["seconds"]},
                fractions={str(d): dict(
                    k=at(d)[0]["k"],
                    select=float(np.mean([x["select"] for x in at(d)])),
                    readout={arm: float(np.mean([x[arm]["seconds"] for x in at(d)])) for arm in ARMS8},
                    yes_rate={arm: round(float(np.mean([x[arm]["yes"] > x[arm]["no"] for x in at(d)])), 3) for arm in ARMS8},
                ) for d in ratios},
                e007_mismatch=mismatch)
            out["products"].append(entry)
            b.free()
            torch.cuda.empty_cache()
            log("pilot", name, cat, entry["cells"], "N", entry["n"], f"bank {bank_seconds:.1f}s",
                "same library as E007" if entry["same_library_as_e007"] else "LIBRARY DIFFERS FROM E007",
                f"{entry['seconds_per_image']:.2f} s/img", f"peak {entry['peak_allocated'] / 2**30:.2f} GiB",
                f"E007 mismatches {len(mismatch)}", *mismatch[:4])
            for d in ratios:
                f = entry["fractions"][str(d)]
                log("   1/%d" % d, "k", f["k"], f"select {f['select']:.3f}s",
                    "readout", {a: round(v, 3) for a, v in f["readout"].items()})
    out.update(ended=time.time(), images=sum(e["images"] for e in out["products"]),
               mismatches=sum(len(e["e007_mismatch"]) for e in out["products"]),
               same_libraries=all(e["same_library_as_e007"] for e in out["products"]))
    job.write_text(json.dumps(dict(kind="pilot", gpu=args.gpu, start=started, end=out["ended"],
                                   name=f"pilot-{args.tag}-gpu{args.gpu}-{stamp}", images=out["images"]), sort_keys=True))
    target = R / "pilot" / f"{args.tag}-gpu{args.gpu}-{stamp}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, sort_keys=True, indent=1))
    log("pilot written", target, "mismatches", out["mismatches"], "same libraries", out["same_libraries"])


if __name__ == "__main__":
    main()
