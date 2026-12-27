"""Run a deterministic object shard of the intervention grid on fit normals."""

import argparse
from collections import defaultdict
from functools import partial
import json
import os
from pathlib import Path
from time import monotonic, perf_counter

import numpy as np
import torch

from synth.edits import TEMPLATES, SEED, G, base_image, cheap_features, digest, layouts, triplet

PRODUCTS = ("bottle_cap", "usb_adaptor")
VARIANTS = ("base", "defect", "light")


def select(path, products, start, stop, shards, shard):
    assert 0 <= shard < shards and 0 <= start < stop
    pool = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["role"] == "fit" and row["product"] in products:
            assert row["product"] in PRODUCTS and row["label"] == 0
            pool[row["product"]].append(row)
    selected = []
    for p in products:
        ranked = sorted(pool[p], key=lambda row: digest(f'{SEED}:{row["id"]}'.encode()))
        if stop > len(ranked):
            raise ValueError((p, stop, len(ranked)))
        selected.extend(ranked[start:stop][shard::shards])
    assert selected and len(selected) == len({r["id"] for r in selected})
    return selected


def evaluate(engine, p, ix, coords):
    visual = p["visual"]
    assert visual.ndim == 2 and len(visual) == G**2
    before = perf_counter()
    if ix is None:
        rows = visual.view(G // 2, 2, G // 2, 2, -1).float().mean((1, 3)).flatten(0, 1).to(visual.dtype)
    else:
        rows = visual.index_select(0, torch.as_tensor(ix, device=visual.device))
    ans = engine.read(p, rows, coords.tolist())
    elapsed = perf_counter() - before
    assert ans["k"] == len(coords) and ans["first_length"] == ans["text"] + len(coords)
    assert np.isfinite(ans["score"]) and abs(ans["score"] - ans["yes"] + ans["no"]) < 1e-4
    return dict(ans, read_s=elapsed)


@torch.inference_mode()
def measure(engine, image, row, templates, seed):
    base = base_image(image)
    cached = {}
    prepared = None
    for template in templates:
        variants, edit = triplet(base, template, seed)
        out = dict(
            id=row["id"], product=row["product"], size=[row["width"], row["height"]], edit=edit, variants={}
        )
        for label, variant in zip(VARIANTS, variants):
            feats = cheap_features(variant, template)
            if label == "base" and prepared is not None:
                p, elapsed = prepared
            else:
                before = perf_counter()
                p = engine.prepare(variant, side=672, taps=())
                if p["visual"].is_cuda:
                    torch.cuda.synchronize()
                elapsed = perf_counter() - before
                if label == "base":
                    prepared = p, elapsed
            answers = {}
            for arm, (ix, coords) in layouts(template).items():
                key = (None if ix is None else tuple(ix), tuple(coords))
                if label == "base" and key in cached:
                    ans = cached[key]
                else:
                    ans = evaluate(engine, p, ix, coords)
                    if label == "base":
                        cached[key] = ans
                answers[arm] = ans
            out["variants"][label] = dict(features=feats, prepare_s=elapsed, answers=answers)
        yield out


def utility(record, arm):
    base, defect, light = [record["variants"][v]["answers"][arm]["score"] for v in VARIANTS]
    j = defect - max(base, light)
    return dict(
        base=base,
        d=defect - base,
        n=light - base,
        j=j,
        win=int(j > 0),
        tie=int(j == 0),
        fp=int(light > 0),
        base_pos=int(base > 0),
        tp=int(defect > 0),
    )


def summarize(records):
    assert len({(r["id"], r["edit"]["template"]) for r in records}) == len(records)
    keys = records[0]["variants"]["base"]["answers"]
    baseline = [utility(r, "k144") for r in records]
    summary = {}
    for arm in keys:
        obs = [utility(r, arm) for r in records]
        means = {k: float(np.mean([x[k] for x in obs])) for k in obs[0]}
        for col in ("win", "tp", "fp"):
            means[col + "_up"] = sum(x[col] > b[col] for x, b in zip(obs, baseline))
            means[col + "_down"] = sum(x[col] < b[col] for x, b in zip(obs, baseline))
        summary[arm] = means
    return dict(items=len({r["id"] for r in records}), triplets=len(records), arms=summary)


def main():
    from roles.data import load_rgb
    from engine import Engine

    parser = argparse.ArgumentParser()
    parser.add_argument("--templates", type=int, nargs="+", choices=range(len(TEMPLATES)), default=[0, 1])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--products", nargs="+", choices=PRODUCTS, default=PRODUCTS)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    out = Path(os.environ["IED_OUT"])
    manifest = Path(os.environ["IED_ROOT"]) / "roles/manifest.jsonl"
    rows = select(manifest, args.products, args.start, args.stop, args.shards, args.shard)
    assert len(args.templates) == len(set(args.templates))
    config = dict(
        args=vars(args),
        inputs=[r["id"] for r in rows],
        manifest_hash=digest(manifest.read_bytes()),
        layouts={},
    )
    for t in args.templates:
        config["layouts"][t] = {
            name: [None if ix is None else ix.tolist(), pos.tolist()]
            for name, (ix, pos) in layouts(t).items()
        }
    dump = partial(json.dumps, allow_nan=False)
    (out / "selection.json").write_text(dump(config))
    engine = Engine()
    records = []
    with (out / "triplets.jsonl").open("x") as stream:
        for i, row in enumerate(rows):
            if monotonic() > float(os.environ["IED_STOP_AT"]):
                raise SystemExit(75)
            before = perf_counter()
            for rec in measure(engine, load_rgb(row), row, args.templates, args.seed):
                print(dump(rec), file=stream, flush=True)
                records.append(rec)
            print(i + 1, len(rows), row["product"], "seconds", perf_counter() - before, flush=True)
    assert [(r["id"], r["edit"]["template"]) for r in records] == [
        (r["id"], t) for r in rows for t in args.templates
    ]
    summary = {prod: summarize([r for r in records if r["product"] == prod]) for prod in args.products}
    print(dump(summary))
    (out / "summary.json").write_text(dump(summary))


if __name__ == "__main__":
    main()
