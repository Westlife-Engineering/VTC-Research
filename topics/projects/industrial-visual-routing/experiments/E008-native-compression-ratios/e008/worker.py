"""One persistent process per physical GPU.

It claims shards of every wave from the file queue, keeps one product library while the product
does not change, and leaves the card when no claimable shard remains or the stop time is due.
Queue, re-queue rules and ledger are E007's (``e007.worker``, ``e007.fleet``); a shard's kind
selects what is measured, so later waves add modules without touching this file.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback

from .common import ARMS8, R, code_hashes, git_head, load, log, sha256_bytes  # noqa: F401  (also puts E007 on the path)
from e007.worker import claim

from .sweep import needs_library


class Worker:
    def __init__(self, engine, gpu, cfg):
        import torch
        from .common import core_hashes
        self.engine, self.gpu, self.cfg = engine, gpu, cfg
        self.torch = torch
        self.R = R
        (R / "logs").mkdir(parents=True, exist_ok=True)
        (R / "workers").mkdir(parents=True, exist_ok=True)
        self.state = R / "workers" / f"gpu{gpu}.json"
        self.started = time.time()
        self.datasets = {}
        self.current = None
        self.stats = dict(images=0, shards=0, banks=0, busy=0.0)
        self.identity = dict(gpu=gpu, pid=os.getpid(), uuid=os.environ.get("CUDA_VISIBLE_DEVICES"),
                             started=self.started, core=core_hashes(), code=code_hashes(), git=git_head(),
                             config={k: v for k, v in cfg.items() if k in ("resize", "max_pixels", "verify")})

    def dataset(self, name):
        if name not in self.datasets:
            from e007.data import Dataset
            self.datasets[name] = Dataset(name)
        return self.datasets[name]

    def heartbeat(self, **extra):
        tmp = self.state.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(self.identity, updated=time.time(), **extra), sort_keys=True))
        os.replace(tmp, self.state)

    def library(self, ds, cat):
        """Keep one product library on the GPU; rebuild only when the product changes."""
        from e007 import bank as bankmod
        from .sweep import Library
        if self.current and self.current[:2] == (ds, cat):
            return self.current[2]
        if self.current:
            self.current[2].free()
            self.current = None
        folder = bankmod.build(self.engine, self.dataset(ds), cat, self.cfg)
        self.current = (ds, cat, Library(folder, self.engine.device))
        return self.current[2]

    def run(self):
        try:
            self.loop()
        finally:
            self.exit()

    def loop(self):
        stop = self.cfg.get("stop_after")
        prefer = None
        while True:
            if stop and time.time() >= stop:
                log("stop time reached; no new shard is claimed")
                break
            if str(self.gpu) in (R / "RESTART").read_text().split() if (R / "RESTART").exists() else False:
                log("restart requested for this card; the worker leaves at the shard boundary")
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
                    self.current[2].free()
                    self.current = None
                    self.stats["banks"] += 1
                    info = dict(kind="bank", images=0)
                else:
                    b = self.library(shard["ds"], shard["cat"]) if needs_library(shard) else None
                    info = self.run_shard(b, shard)
                    self.stats["images"] += info["images"]
                    self.stats["shards"] += 1
            except Exception:
                self.fail(shard)
                raise
            self.stats["busy"] += time.time() - t0
            self.finish(shard, dict(info, seconds=time.time() - t0))
            log("done", shard["key"], info["images"], f"{time.time() - t0:.0f}s")

    def exit(self):
        """This worker's window for the ledger, also after a failure."""
        torch = self.torch
        if self.current:
            self.current[2].free()
        try:
            torch.cuda.synchronize()
        except RuntimeError:
            pass
        record = dict(self.identity, ended=time.time(), **self.stats,
                      peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
        with (R / "workers" / f"gpu{self.gpu}.exit-{self.started:.0f}.json").open("w") as fp:
            json.dump(record, fp, sort_keys=True)
        self.state.unlink(missing_ok=True)
        log("worker exit", self.gpu, self.stats, f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")

    def run_shard(self, b, shard):
        from .common import R
        from .sweep import measure
        ds = self.dataset(shard["ds"])
        byid = {s["id"]: s for s in ds.cal + ds.test}
        rows, began = [], time.time()
        for i, sid in enumerate(shard["ids"]):
            record = measure(self.engine, b, byid[sid], self.cfg, shard)
            assert record["split"] == shard["phase"] and record["category"] == shard["cat"]
            rows.append(record)
            done = i + 1
            self.heartbeat(key=shard["key"], kind=shard["kind"], product=f"{shard['ds']}-{shard['cat']}",
                           phase=shard["phase"], done=done, of=len(shard["ids"]),
                           seconds_per_image=(time.time() - began) / done,
                           eta=time.time() + (time.time() - began) / done * (len(shard["ids"]) - done))
        out = R / "out" / shard["kind"] / shard["ds"] / shard["cat"] / shard["phase"] / shard["key"]
        out.parent.mkdir(parents=True, exist_ok=True)
        body = "".join(json.dumps(r, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n" for r in rows)
        assert len({r["id"] for r in rows}) == len(rows), "duplicate image in a shard"
        tmp = out.with_suffix(".jsonl.partial")
        tmp.write_text(body)
        os.replace(tmp, out.with_suffix(".jsonl"))
        info = dict(kind=shard["kind"], images=len(rows), arms=shard.get("arms", list(ARMS8)),
                    ratios=list(shard["ratios"]), jsonl=str(out.with_suffix(".jsonl").relative_to(R)),
                    jsonl_sha256=sha256_bytes(body.encode()))
        if b is not None:
            info.update(bank=b.hash, cells=list(b.shape))
        return info

    def finish(self, shard, info):
        """E007.worker.Worker.finish"""
        active, done = R / "queue/active", R / "queue/done"
        done.mkdir(parents=True, exist_ok=True)
        path = active / f"{shard['key']}.json"
        tmp = done / f".{shard['key']}.tmp"
        tmp.write_text(json.dumps(dict(shard, finished=time.time(), **info), sort_keys=True))
        os.replace(tmp, done / f"{shard['key']}.json")
        path.unlink()

    def fail(self, shard):
        """Park the shard with its traceback. The fleet re-queues it up to two more times."""
        from .common import R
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
    from e007.vision import Engine
    cfg = load(R / "config.json")
    from .common import core_hashes
    assert cfg["core"] == core_hashes(), "the code on disk is not the planned one: python -m e008.fleet replan-code"
    engine = Engine()
    import torch
    torch.cuda.reset_peak_memory_stats()
    Worker(engine, args.gpu, {k: v for k, v in cfg.items()
                              if k in ("resize", "max_pixels", "verify", "stop_after")}).run()


if __name__ == "__main__":
    main()
