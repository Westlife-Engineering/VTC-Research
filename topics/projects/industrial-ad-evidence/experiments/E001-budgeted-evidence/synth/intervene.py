"""AD02. Factorial pooling interventions and brightness-matched nuisance variants."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic, perf_counter

import numpy as np
from PIL import Image
import torch

from synth.edits import base_image, digest, layouts, SEED, TEMPLATES, triplet
from synth.measure import evaluate, PRODUCTS, select


def magnitudes(diff):
    return np.abs(diff).sum(), np.linalg.norm(diff)


def lights(variants, edit):
    """Two additional nuisance renderings. All edits share center and sign."""
    base, defect, light = variants
    x, y = edit["xy"]
    sign = edit["sign"]
    win = np.s_[y - 16 : y + 17, x - 16 : x + 17, :]
    tile = np.asarray(base)[win].astype(float)
    targets = magnitudes(np.asarray(defect)[win] - tile)
    yy, xx = np.mgrid[-16:17, -16:17]
    angle = edit["angle"]
    u = xx * np.cos(angle) + yy * np.sin(angle)
    v = yy * np.cos(angle) - xx * np.sin(angle)
    shape = np.exp(-0.5 * ((u / 5.0) ** 2 + (v / 4.0) ** 2))

    def match(profile, which):
        lo, hi = 0.0, 255.0
        for _ in range(15):
            amp = (lo + hi) / 2
            arr = (tile + sign * amp * profile[..., None]).round().clip(0, 255)
            if magnitudes(arr - tile)[which] > targets[which]:
                hi = amp
            else:
                lo = amp
        return arr

    wide = match(shape, 0)
    lo, hi = 0.7, 5.0
    for _ in range(12):
        width = (lo + hi) / 2
        close = match(np.exp(-0.5 * (yy**2 + xx**2) / width**2), 1)
        if magnitudes(close - tile)[0] > targets[0]:
            hi = width
        else:
            lo = width

    def image(arr):
        pixels = np.asarray(base).copy()
        pixels[win] = arr
        return Image.fromarray(pixels)

    ims = dict(base=base, defect=defect, light=light, wide=image(wide), compact=image(close))
    info = {}
    for key, im in ims.items():
        delta = np.asarray(im)[win] - tile
        a, b = magnitudes(delta)
        assert (delta * sign >= 0).all()
        info[key] = dict(
            l1=float(a), l2=float(b), pixels=int((delta != 0).any(-1).sum()), rgb=digest(im.tobytes())
        )
    assert abs(info["wide"]["l1"] / targets[0] - 1) < 0.01
    assert abs(info["compact"]["l1"] / targets[0] - 1) < 0.025
    assert abs(info["compact"]["l2"] / targets[1] - 1) < 0.01
    return ims, info


def mixed(engine, prep, t, which):
    # Keep NW coordinates fixed. Pool only the target 2x2 region or its complement.
    ix, _ = layouts(t)["k144"]
    _, r, c, *_ = TEMPLATES[t]
    pos = r // 2 * 12 + c // 2
    rows = prep["visual"]
    means = rows.reshape(12, 2, 12, 2, -1).float().mean((1, 3)).flatten(0, 1).to(rows.dtype)
    centers = rows[torch.as_tensor(ix, device=rows.device)]
    if which == "local":
        centers[pos] = means[pos]
        out = centers
    else:
        assert which == "rest"
        means[pos] = centers[pos]
        out = means
    return engine.read(prep, out, ix.tolist())


@torch.inference_mode()
def measure(engine, row, base, templates):
    cached = {}
    prepared = None
    for t in templates:
        variants, edit = triplet(base, t)
        ims, info = lights(variants, edit)
        obs = dict(id=row["id"], product=row["product"], template=t, edit=edit, matching=info, scores={})
        grid = layouts(t)
        for label, im in ims.items():
            if label == "base" and prepared is not None:
                prep = prepared
            else:
                prep = engine.prepare(im)
                if label == "base":
                    prepared = prep
            scores = obs["scores"][label] = {}
            for arm in ("k144", "mean", "k288", "full", "swap", "local", "rest"):
                key = (arm, t // 2 if arm in ("swap", "local", "rest") else None)
                if label == "base" and key in cached:
                    ans = cached[key]
                else:
                    if arm in ("local", "rest"):
                        ans = mixed(engine, prep, t, arm)
                    else:
                        ans = evaluate(engine, prep, *grid[arm])
                    if label == "base":
                        cached[key] = ans
                assert ans["k"] == dict(k288=288, full=576).get(arm, 144)
                assert ans["first_length"] == ans["k"] + ans["text"] and np.isfinite(ans["score"])
                scores[arm] = ans["score"]
        yield obs


def summarize(data):
    summary = {}
    for label in ("light", "wide", "compact"):
        summary[label] = {}
        for arm in data[0]["scores"]["base"]:
            a, b, c = np.array([[r["scores"][v][arm] for v in ("base", "defect", label)] for r in data]).T
            j = b - np.maximum(a, c)
            summary[label][arm] = dict(
                n=len(data),
                win=int((j > 0).sum()),
                j=float(j.mean()),
                d=float((b - a).mean()),
                light=float((c - a).mean()),
            )
    return summary


def main():
    from engine import Engine
    from roles.data import load_rgb

    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--templates", type=int, nargs="+", choices=(0, 1, 4, 5), default=[0, 1, 4, 5])
    args = parser.parse_args()
    out = Path(os.environ["IED_OUT"])
    manifest = Path(os.environ["IED_ROOT"]) / "roles/manifest.jsonl"
    rows = select(manifest, PRODUCTS, args.start, args.stop, args.shards, args.shard)
    (out / "selection.json").write_text(
        json.dumps(
            dict(
                inputs=[r["id"] for r in rows],
                args=vars(args),
                manifest_hash=digest(manifest.read_bytes()),
                seed=SEED,
            )
        )
    )
    engine = Engine()
    records = []
    with (out / "interventions.jsonl").open("x") as f:
        for i, row in enumerate(rows):
            before = perf_counter()
            if monotonic() > float(os.environ["IED_STOP_AT"]):
                raise SystemExit(75)
            for obs in measure(engine, row, base_image(load_rgb(row)), args.templates):
                print(json.dumps(obs, allow_nan=False), file=f, flush=True)
                records.append(obs)
            print(i + 1, len(rows), row["product"], "seconds", perf_counter() - before, flush=True)
    assert [(r["id"], r["template"]) for r in records] == [
        (row["id"], t) for row in rows for t in args.templates
    ]
    summary = {p: summarize([r for r in records if r["product"] == p]) for p in PRODUCTS}
    (out / "summary.json").write_text(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
