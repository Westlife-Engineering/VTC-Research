"""Offline feature stage: per-item selection signals from both towers, computed once and stored compactly."""
from __future__ import annotations

import argparse
import json
import time

import torch

from . import signals
from .cohort import Sample, view_key
from .images import load
from .runlog import Ledger, progress, stage, tensor_digest

TAPS = (7, 8, 15, 16, 23, 24, 31, 32)
HW = (24, 24)


def depths(query, support):
    """Deviation, nearest match and five nearest neighbours of every cell at every tapped block."""
    out = {name: [] for name in ("dev", "match_cell", "match_sub", "top5_pos", "top5_cos")}
    for k in TAPS:
        dev, cell, sub, per_sub = signals.local_deviation(query[f"h{k}"], support[f"h{k}"], HW)
        pos, cos = signals.top5_neighbors(query[f"h{k}"], support[f"h{k}"], per_sub.argmax(-1))
        for name, value in zip(out, (dev, cell, sub, pos, cos)):
            out[name].append(value)
    out = {name: torch.stack(values) for name, values in out.items()}
    out["concat_dev"] = signals.concat_deviation(query["h32"], support["h32"], HW)
    out["merger_dev"] = signals.merger_deviation(query["z"], support["z"], HW)
    return out


def qwen_item(host, support, item):
    px, grid = item
    query = host.features(px, grid)
    found = depths(query, support)
    found["z"] = query["z"]
    found["div"] = torch.tensor(signals.diversity(query["z"], 72), dtype=torch.long)
    return found, 1


def ad_item(host, support_px, item):
    """Stock paired pass with the support pixels, plus the query's self-comparison for the comparison signal."""
    (px, _), = (item,)
    feats, compare = host.vision(torch.cat([support_px, px]), 2)
    paired = host.compare([feats[0]["pre"], feats[1]["pre"]])["encoded"][1]
    alone = host.self_compare(feats[1]["pre"])["encoded"][1]
    found = depths(feats[1], feats[0])
    found["cmp_dev"] = signals.compare_signal(paired, alone, host.inverse)
    found["cmp_norm"] = compare[1].float().norm(dim=-1)
    return found, 3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen", "ad"), required=True)
    parser.add_argument("--small", action="store_true", help="only the fixed small batch")
    parser.add_argument("--support", choices=("R1", "R2"), default="R1",
                        help="normal image the deviation signals are computed against (R2: small batch only)")
    args = parser.parse_args()
    sample = Sample()
    if args.model == "qwen":
        from .qwen import QwenHost
        host = QwenHost()
    else:
        from .adcopilot import ADHost
        host = ADHost()
    ledger = Ledger(f"extract:{args.model}" + ("" if args.support == "R1" else f":{args.support.lower()}"), run=sample.run)
    folder = sample.run / ("features" if args.support == "R1" else f"features-{args.support.lower()}") / args.model
    folder.mkdir(parents=True, exist_ok=True)
    index_path = folder / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    pairs = sample.pairs if args.support == "R1" and not args.small else sample.small_pairs()
    with stage(ledger, pairs=0, items=0, vision_passes=0):
        for pair in pairs:
            support_id = pair["support"][args.support]
            ledger.add(pairs=1)
            support = load(sample.support_image(support_id), host.device)
            with torch.no_grad():
                if args.model == "qwen":
                    support = host.features(*support)
                for side, item in sample.sides(pair):
                    key = view_key(item["view_id"])
                    if key in index:
                        continue
                    pixels = load(sample.data / item["image"], host.device)
                    begin = time.time()
                    found, passes = (qwen_item(host, support, pixels) if args.model == "qwen"
                                     else ad_item(host, support[0], pixels))
                    seconds = time.time() - begin
                    data = {name: value.cpu() for name, value in found.items()}
                    data.update(view_id=item["view_id"], support_view_id=support_id, support=args.support, taps=TAPS)
                    torch.save(data, folder / f"{key}.pt")
                    index[key] = dict(view_id=item["view_id"], support_view_id=support_id, support=args.support,
                                      product=item["product"], camera=item["camera"], role=item["role"],
                                      small_batch=item["small_batch"], pixel_sha256=tensor_digest(pixels[0]),
                                      file=f"{key}.pt", seconds=round(seconds, 4))
                    ledger.add(items=1, vision_passes=passes)
                    index_path.write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")
        ledger.notes(items=len(index), pairs=len(pairs), manifest_sha256=sample.manifest_sha256)
        progress(f"extract:{args.model}:{args.support} done: {len(index)} items")


if __name__ == "__main__":
    main()
