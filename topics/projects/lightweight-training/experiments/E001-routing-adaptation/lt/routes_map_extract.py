"""CPU-only measurement of fixed visual evidence on the E001 route training panel."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

import torch

from .data import load_rows
from .host import freeze_key
from .locks import ROOT, digest
from .routes import Routes
from .routes_map import all_maps

TRAIN = ROOT / "manifests/route.jsonl"
SHA = "0d34b6ea2ae1b87f2a7548a88be6148354255776f19f73f456517dc433c0e43a"


def panel():
    assert digest(TRAIN) == SHA
    rows = load_rows(TRAIN)
    assert len(rows) == len({r["object_id"] for r in rows}) == 768
    assert all(r["role"] == r["support_role"] == "train" for r in rows)
    for key, ref in (("group_id", "support_group_ids"), ("image_sha256", "support_sha256s")):
        assert {r[key] for r in rows}.isdisjoint(r[ref][0] for r in rows)
    return rows


def load(vid, sha):
    key = freeze_key(448, vid, sha, (16,))
    ident = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    path = ROOT / "cache/vision-448" / (ident + ".pt")
    item = torch.load(path, map_location="cpu", weights_only=True)
    assert item["key"] == key and item["id"] == ident
    data = item["data"]
    assert data["hw"] == (16, 16) and data["h16"].shape == (256, 4, 1280)
    assert data["h16"].dtype == torch.bfloat16 and torch.isfinite(data["h16"]).all()
    return data, ident, digest(path)


def main(out, variant):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 6
    rows = panel()
    if variant == "mix":
        from .routes_map_mix import mix_maps as measure
    else:
        measure = all_maps
    begin = time.monotonic()
    support = lru_cache(maxsize=120)(load)
    with (out / "maps.jsonl").open("x") as stream:
        for i, row in enumerate(rows):
            q, query_key, query_hash = load(row["view_id"], row["image_sha256"])
            r, support_key, support_hash = support(row["support_view_ids"][0], row["support_sha256s"][0])
            pair = Routes(q, [r])
            maps = measure(pair)
            assert all(m.shape == (256,) and torch.isfinite(m).all() for m in maps.values())
            if i % 32 == 0:
                if variant == "mix":
                    from .routes_map import spatial_evidence
                    assert torch.equal(maps["wide"], spatial_evidence(pair, "wide")[1])
                else:
                    assert maps["global"].tolist() == pair.deviation
                print(i, round(time.monotonic()-begin, 3), flush=True)
            item = dict(view=row["view_id"], group=row["group_id"], query_key=query_key,
                        query_hash=query_hash, support_key=support_key, support_hash=support_hash,
                        maps={k: v.tolist() for k, v in maps.items()})
            stream.write(json.dumps(item, allow_nan=False, separators=(",", ":")) + "\n")
    print("complete", len(rows), support.cache_info(), digest(out / "maps.jsonl"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--variant", choices=("first", "mix"), default="first")
    args = parser.parse_args()
    main(args.out, args.variant)
