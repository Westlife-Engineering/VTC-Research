"""Blind coordinate controls. All arms keep the original grid and 16+24 budget.

Pass --bank <P run> before or after the usual inc_native arguments. The
diagnostic bank supplies coordinates only. R2 changes the current pair's
support but the bank always retains P R1. The two refvalue arms replace
the 24 query values with the current support at exactly those coordinates.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import torch

from . import inc_routes as base
from .cohort import read_lines, view_key
from .config import digest
from .features import TAPS
from .runlog import tensor_digest
from .signals import topk_stable

ARMS = ("blind24.pool", "grid24.pool", "div24.pool", "late24.pool.refvalue",
        "blind24.pool.refvalue", "late24.pool")
# Accepted P records and the R direct-score audit of P feature files.
BANK_FILES = {
    "data/items.jsonl": "8fe9ad8c985acd61d02c8f849c0104e2d6304acbd929e5fb653ecacbd3322cc8",
    "data/pairs.jsonl": "f69b6b394ce5c76054aecd3c925a8564b197dbc5fd599fb2edc4a4c558d8722b",
}
R_AUDIT = "20261229T054014Z-gpu41-6d7a3d3576cb4642bec5374f509222da/summary/direct/audit.json"
AUDIT_SHA = "1566c670496715bc1e568621162caabc6969db24fd72362aab0bdaafb7d2b369"


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def identity(row):
    # Neither filenames nor class labels enter the randomization.
    return {k: row[k] for k in ("product", "camera", "pair_id", "group_id",
                               "image_sha256", "resized_sha256")}


def assign(target, pool):
    eligible = [r for r in pool if (r["product"], r["camera"]) == (target["product"], target["camera"])
                and all(r[k] != target[k] for k in ("pair_id", "group_id", "image_sha256", "resized_sha256"))]
    require(eligible, "no independent P donor")

    def priority(r):
        key = "e002-blind-v1/" + target["resized_sha256"] + "/" + r["resized_sha256"]
        return hashlib.sha256(key.encode()).hexdigest()

    donor = min(eligible, key=priority)
    return donor, len(eligible), priority(donor)


class Bank:
    def __init__(self, root):
        root = Path(root).resolve(strict=True)
        for rel, sha in BANK_FILES.items():
            require(digest(root/rel) == sha, "P bank changed")
        audit = root.parent/R_AUDIT
        require(digest(audit) == AUDIT_SHA, "P cache audit changed")
        self.hashes = json.loads(audit.read_text())["hashes"]
        self.folder = root/"features/qwen"
        self.pool = defaultdict(list)
        self.entries = {}
        self.loaded = {}
        pairs = {p["pair_id"]: p["support"]["R1"] for p in read_lines(root/"data/pairs.jsonl")}
        for item in read_lines(root/"data/items.jsonl"):
            r = identity(item)
            self.pool[r["product"], r["camera"]].append(r)
            self.entries[r["resized_sha256"]] = (item["view_id"], pairs[r["pair_id"]])
        require(len(self.entries) == 360 and len(self.pool) == 90, "unexpected P population")

    def get(self, item):
        t = identity(item)
        donor, n, draw = assign(t, self.pool[t["product"], t["camera"]])
        key = donor["resized_sha256"]
        if key not in self.loaded:
            view, support = self.entries[key]
            path = self.folder/(view_key(view)+".pt")
            sha = digest(path)
            require(sha == self.hashes[str(path)], "changed P donor features")
            f = torch.load(path, weights_only=True, map_location="cpu")
            require((f["view_id"], f["support_view_id"], f["support"], tuple(f["taps"]))
                    == (view, support, "R1", TAPS), "P donor identity")
            cells = sorted(topk_stable(f["dev"][TAPS.index(24)], 24))
            self.loaded[key] = dict(donor_sha=key, donor_pair=donor["pair_id"], cache_sha=sha,
                                    support="R1", cells=cells)
        return dict(self.loaded[key], eligible=n, draw=draw)


def route(arm, x, z, seed):
    if arm == "q16.pool":  # native --witness only
        return base.route(arm, x, z, seed)
    require(arm in ARMS, "unknown blind route")
    mode = arm.split(".")[0]
    donor = x["blind"] if mode == "blind24" else None
    late = base.select("late24", x, seed)
    if mode == "blind24":
        cells = torch.tensor(donor["cells"], device=z.device)
    elif mode == "div24":
        # extract.qwen_item stores the greedy order, not raster-sorted IDs.
        cells = x["div"][:24].to(z.device).sort().values
    elif mode == "grid24":
        cells = base.select(mode, x, seed)
    else:
        cells = late
    require(cells.numel() == 24 and cells.dtype == torch.long and bool((cells.diff() > 0).all())
            and 0 <= int(cells[0]) and int(cells[-1]) < 576, "invalid 24-cell route")
    proxy = arm.endswith(".refvalue")
    q = x["z"]
    r, anchors, info = base.reference("pool", z, q, cells)
    v = (z if proxy else q).index_select(0, cells)
    require(r.dtype == v.dtype == z.dtype == q.dtype == torch.bfloat16 and len(r) == 16
            and torch.isfinite(r).all() and torch.isfinite(v).all(), "invalid blind values")
    actual = cells.tolist()
    changed = int((v != q[cells]).any(dim=1).sum())
    sel = dict(query_mode=mode, query_cells=actual, ref_mode="pool", ref_anchors=anchors.tolist(),
               reference=info, expression="refvalue" if proxy else None,
               reference_stats=base.descriptor(r), query_stats=base.descriptor(v),
               blind=donor, diagnostic=proxy or donor is not None,
               overlap_h24=len(set(late.tolist()).intersection(actual)),
               changed_rows=changed, support_z_sha=x["support_z_sha"],
               support_at_cells_sha=tensor_digest(z[cells]))
    return r, anchors, v, cells, sel


def main():
    from . import inc_native as native
    extra = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    extra.add_argument("--bank", required=True, type=Path)
    opt, rest = extra.parse_known_args()
    old = sys.argv, native.routes, native.load_query
    try:
        sys.argv = [sys.argv[0], *rest]
        args = native.arguments()
        require(set(args.arms) <= set(ARMS), "unexpected arm")
        bank = Bank(opt.bank)

        def load(host, sample, item, sup, ref, refid, ledger, cache):
            x, path = old[2](host, sample, item, sup, ref, refid, ledger, cache)
            if any(a.startswith("blind24.") for a in args.arms):
                x["blind"] = bank.get(item)
            x["support_z_sha"] = tensor_digest(ref["z"])
            return x, path

        native.routes = sys.modules[__name__]
        native.load_query = load
        native.run(args)
    finally:
        sys.argv, native.routes, native.load_query = old


if __name__ == "__main__":
    main()
