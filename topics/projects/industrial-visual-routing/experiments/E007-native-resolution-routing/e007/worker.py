"""One persistent process per physical GPU. It claims shards from the file queue, builds a
product library at most once per process, and leaves the card when no claimable shard remains
or the daily stop is due. A failed shard parks itself with its traceback and ends the process."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np


def claim(prefer=None):
    """Rename the first claimable shard out of ``pending``; prefer the worker's current product."""
    from .common import R
    pending, active = R / "queue/pending", R / "queue/active"
    active.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in pending.glob("*.json"))
    if prefer:
        same = [n for n in names if f"--{prefer}." in n]
        names = same + [n for n in names if n not in same]
    for name in names:
        try:
            os.rename(pending / name, active / name)
        except OSError:
            continue
        shard = json.loads((active / name).read_text())
        shard["key"] = name[:-5]
        return shard
    return None


class Worker:
    def __init__(self, engine, gpu, cfg):
        import torch
        from .common import R, code_hashes, git_head
        self.engine, self.gpu, self.cfg = engine, gpu, cfg
        self.torch = torch
        self.R = R
        (R / "logs").mkdir(parents=True, exist_ok=True)
        (R / "workers").mkdir(parents=True, exist_ok=True)
        self.state = R / "workers" / f"gpu{gpu}.json"
        self.started = time.time()
        self.datasets = {}
        self.current = None
        self.identity = dict(gpu=gpu, pid=os.getpid(), uuid=os.environ.get("CUDA_VISIBLE_DEVICES"),
                             started=self.started, code=code_hashes(), git=git_head(), config=cfg)

    def dataset(self, name):
        if name not in self.datasets:
            from .data import Dataset
            self.datasets[name] = Dataset(name)
        return self.datasets[name]

    def heartbeat(self, **extra):
        tmp = self.state.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(self.identity, updated=time.time(), **extra), sort_keys=True))
        os.replace(tmp, self.state)

    def library(self, ds, cat):
        """Keep one product library on the GPU; rebuild only when the product changes."""
        from . import bank as bankmod
        if self.current and self.current[:2] == (ds, cat):
            return self.current[2]
        if self.current:
            self.current[2].free()
            self.current = None
        folder = bankmod.build(self.engine, self.dataset(ds), cat, self.cfg)
        if self.current is None:
            self.current = (ds, cat, bankmod.Bank(folder, self.engine.device))
        return self.current[2]

    def run(self):
        from .common import R, log
        stop = self.cfg.get("stop_after")
        stats = dict(images=0, shards=0, banks=0, busy=0.0)
        prefer = None
        while True:
            if stop and time.time() >= stop:
                log("daily stop reached; no new shard is claimed")
                break
            shard = claim(prefer)
            if shard is None:
                break
            prefer = f"{shard['ds']}-{shard['cat']}"
            t0 = time.time()
            try:
                if shard["kind"] == "bank":
                    self.heartbeat(key=shard["key"], kind="bank")
                    self.library(shard["ds"], shard["cat"])
                    if self.current:
                        self.current[2].free()
                        self.current = None
                    stats["banks"] += 1
                    info = dict(kind="bank")
                else:
                    b = self.library(shard["ds"], shard["cat"])
                    info = self.run_shard(b, shard)
                    stats["images"] += info["images"]
                    stats["shards"] += 1
            except Exception:
                self.fail(shard)
                raise
            stats["busy"] += time.time() - t0
            self.finish(shard, dict(info, seconds=time.time() - t0))
            log("done", shard["key"], info.get("images", "library"), f"{time.time() - t0:.0f}s")
        if self.current:
            self.current[2].free()
        torch = self.torch
        torch.cuda.synchronize()
        record = dict(self.identity, ended=time.time(), **stats,
                      peak_allocated=torch.cuda.max_memory_allocated(),
                      peak_reserved=torch.cuda.max_memory_reserved())
        with (self.R / "workers" / f"gpu{self.gpu}.exit-{self.started:.0f}.json").open("w") as fp:
            json.dump(record, fp, sort_keys=True)
        self.state.unlink(missing_ok=True)
        log("worker exit", self.gpu, stats, f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    def run_shard(self, b, shard):
        from .common import ARMS, ENDPOINTS, R, sha256_bytes
        from .score import process_image
        ds = self.dataset(shard["ds"])
        byid = {s["id"]: s for s in ds.cal + ds.test}
        rows, orders = [], {arm: [] for arm in ENDPOINTS}
        began = time.time()
        for i, sid in enumerate(shard["ids"]):
            record, order = process_image(self.engine, b, byid[sid], self.cfg)
            assert record["split"] == shard["phase"] and record["category"] == shard["cat"]
            rows.append(record)
            for arm in ENDPOINTS:
                orders[arm].append(order[arm].astype(np.int16))
            done = i + 1
            self.heartbeat(key=shard["key"], kind="score", product=f"{shard['ds']}-{shard['cat']}",
                           done=done, of=len(shard["ids"]),
                           seconds_per_image=(time.time() - began) / done,
                           eta=time.time() + (time.time() - began) / done * (len(shard["ids"]) - done))
        out = R / "out" / shard["ds"] / shard["cat"] / shard["phase"] / shard["key"]
        out.parent.mkdir(parents=True, exist_ok=True)
        body = "".join(json.dumps(r, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n" for r in rows)
        tmp = out.with_suffix(".jsonl.partial")
        tmp.write_text(body)
        os.replace(tmp, out.with_suffix(".jsonl"))
        tmp = out.with_suffix(".npz.partial")
        with tmp.open("wb") as fp:  # a file object keeps numpy from appending another suffix
            np.savez(fp, **{arm: np.stack(v) for arm, v in orders.items()}, ids=np.array(shard["ids"]))
        os.replace(tmp, out.with_suffix(".npz"))
        return dict(images=len(rows), jsonl=str(out.with_suffix(".jsonl").relative_to(self.R)),
                    jsonl_sha256=sha256_bytes(body.encode()),
                    npz_sha256=sha256_bytes(out.with_suffix(".npz").read_bytes()),
                    bank=b.hash, cells=list(b.shape))

    def finish(self, shard, info):
        active, done = self.R / "queue/active", self.R / "queue/done"
        done.mkdir(parents=True, exist_ok=True)
        path = active / f"{shard['key']}.json"
        tmp = done / f".{shard['key']}.tmp"
        tmp.write_text(json.dumps(dict(shard, finished=time.time(), **info), sort_keys=True))
        os.replace(tmp, done / f"{shard['key']}.json")
        path.unlink()

    def fail(self, shard):
        """Park the shard with its traceback. The fleet re-queues it up to two more times."""
        from .common import R, log
        failed = R / "queue/failed"
        failed.mkdir(parents=True, exist_ok=True)
        attempt = int(shard.get("attempt", 1))
        stamp = time.time_ns()
        text = traceback.format_exc()
        (R / "logs" / f"{shard['key']}.{attempt}.err").write_text(text)
        (R / "queue/active" / f"{shard['key']}.json").rename(failed / f"{shard['key']}.{attempt}.{stamp}.json")
        log("FAILED", shard["key"], "attempt", attempt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True, help="physical index as in nvidia-smi")
    ap.add_argument("--uuid", default="", help="GPU UUID; sets CUDA_VISIBLE_DEVICES")
    args = ap.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.uuid or str(args.gpu)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    from .common import R, load
    from .vision import Engine
    cfg = load(R / "config.json")
    engine = Engine()
    import torch
    torch.cuda.reset_peak_memory_stats()
    Worker(engine, args.gpu, {k: v for k, v in cfg.items()
                              if k in ("resize", "max_pixels", "verify", "stop_after")}).run()


if __name__ == "__main__":
    main()
