"""DOSE7. Matched distant sites with fully crossed raw doses."""

import sys
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from common import OUT, parent_file, save, expired, sha
from contrast.score import P
from scorecard import parents, read, table
from roles.data import load_rgb
from subpatch.collect import Collect
from smalltower.service import upload
from fastpixels import device_rgb
from smalltower.peaks import raster
from susceptibility.design import population
from semanticpair.review_local import choices

DOSES = (0, 24, 64, 112)
SEED = 27671
LEVELS = (
    [(320, a, b) for a in DOSES for b in DOSES]
    + [(640, a, 0) for a in DOSES[1:]]
    + [(640, 0, b) for b in DOSES[1:]]
)


def template(p, i, k, base):
    rng = np.random.default_rng([SEED, P.index(p), i, k])
    a = rng.integers(160, 864, 2)
    b = rng.integers(160, 864, 2)
    while np.linalg.norm(a - b) < 256:
        b = rng.integers(160, 864, 2)
    t = rng.uniform(0, np.pi)
    y, x = np.mgrid[-48:49, -48:49].reshape(2, -1)
    u = x * np.cos(t) + y * np.sin(t)
    v = y * np.cos(t) - x * np.sin(t)
    cost = y * y + x * x if k == 0 else (u / 4) ** 2 + v * v
    q = np.argsort(cost, kind="stable")[:640]
    assert np.max(np.abs(np.r_[x[q], y[q]])) < 48
    pix = np.stack([(r + y[q]) * 1024 + c + x[q] for r, c in (a, b)])
    assert len(np.unique(pix)) == 1280
    src = base[pix].astype(np.int16)
    direction = np.where(np.median(src, axis=(1, 2), keepdims=True) < 127.5, 1, -1)
    trial = src + 112 * direction
    signs = np.where((trial < 0) | (trial > 255), -direction, direction).astype(np.int16)
    assert np.all((src + 112 * signs >= 0) & (src + 112 * signs <= 255))
    return (
        pix,
        signs,
        dict(
            ay=a[0],
            ax=a[1],
            by=b[0],
            bx=b[1],
            angle=t,
            separation=np.linalg.norm(a - b),
            flips=(signs != direction).sum(),
            preference_a=direction[0, 0, 0],
            preference_b=direction[1, 0, 0],
        ),
    )


def render(base, pix, signs, area, a, b):
    update = base.copy()
    take = pix[:, :area]
    delta = signs[:, :area] * np.array([a, b])[:, None, None]
    changed = base[take] + delta
    assert changed.max() <= 255 and changed.min() >= 0
    update[take] = changed
    actual = update[take].astype(int) - base[take]
    energy = (actual**2).sum()
    assert energy == 3 * area * (a * a + b * b)
    assert np.abs(actual).sum() == 3 * area * (a + b)
    return Image.fromarray(update.reshape(1024, 1024, 3)), energy


@torch.inference_mode()
def main():
    asset, source, fixed, head = parents()[:4]
    p = sys.argv[1]
    refs, _, bases = population(p)
    cfg = read(source)
    assert (
        cfg["product"] == p
        and cfg["bases"] == [r["id"] for r in bases]
        and cfg["refs"] == [r["id"] for r in refs]
    )
    with np.load(parent_file(source, "clean.npz")) as f:
        clean = f["field"]
        clean_x = f["values"][:, :, 0]
    with np.load(parent_file(fixed, p + ".npz")) as f:
        threshold = f["mean.score"][:16].max() + 1.5
    with np.load(parent_file(head, p + ".models.npz")) as f:
        w, bias = f["VH.weight"], f["VH.bias"]
    calc = Collect(asset, refs)
    bank = calc.banks[12]
    results = []
    design = []
    fields = []
    areas = []
    directions = []
    for i, r in enumerate(bases):
        base = np.asarray(load_rgb(r)).reshape(-1, 3)
        for k in (0, 1):
            pix, signs, record = template(p, i, k, base)
            areas.append(pix)
            directions.append(signs)
            design.append(dict(id=r["id"], base=i, shape=k, **record))
            for area, a, b in LEVELS:
                expired()
                image, energy = render(base, pix, signs, area, a, b)
                feat = upload(calc.program, device_rgb(image))
                d = bank.whole(F.normalize(feat[-1].float().view(-1, 384), dim=-1))
                score, _, ids = bank.choose(d, "g2")
                site = ids.cpu().numpy()
                heat = raster(d, 20).cpu().numpy()
                values = (
                    F.normalize(feat[0].float().view(-1, 384), dim=-1)
                    .index_select(0, calc.raster)
                    .half()
                    .cpu()
                    .numpy()
                )
                if a == b == 0:
                    np.testing.assert_array_equal(heat, clean[i])
                    np.testing.assert_array_equal(values[site], clean_x[i])
                z = (heat.astype(float) - cfg["mu"]) / cfg["sd"]
                q, _ = choices(r["id"], site, z, values, w, bias)
                x = (float(score) - cfg["mu"]) / cfg["sd"]
                assert abs(z[site].mean() - x) < 1.0e-12
                dist = np.linalg.norm(np.diff(np.stack(np.divmod(site, 20)), axis=1)) * 51.2
                fields.append(heat)
                results.append(
                    dict(
                        id=r["id"],
                        base=i,
                        shape=k,
                        area=area,
                        a=a,
                        b=b,
                        energy=energy,
                        digest=sha(image.tobytes()),
                        first=site[0],
                        second=site[1],
                        distance=dist,
                        score=x,
                        gap=np.ptp(z[site]),
                        vh1=q["first"],
                        vh2=q["options"]["old"],
                        ray=q["options"]["ray.vh"],
                    )
                )
        print(p, i, flush=True)
    table("design.csv", design)
    table("observed.csv", results)
    np.savez_compressed(
        OUT / "heat.npz", fields=np.stack(fields), pix=np.stack(areas), directions=np.stack(directions)
    )
    save(
        "summary.json",
        dict(
            product=p,
            source=source,
            head=head,
            asset=asset,
            fixed=fixed,
            n=len(results),
            seed=SEED,
            threshold=threshold,
            mu=cfg["mu"],
            sd=cfg["sd"],
            doses=DOSES,
            verified="Clean maps and winner block 3 match the DINO26b1 archive.",
        ),
    )


if __name__ == "__main__":
    main()
