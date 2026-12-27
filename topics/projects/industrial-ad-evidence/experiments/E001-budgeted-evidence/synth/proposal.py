"""D3. Matched, randomized single-slot interventions with deployable cell features."""

import argparse
import json
from time import perf_counter

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from common import OUT, PRODUCTS, ROOT, expired, product_rows, save
from roles.data import load_rgb
from synth.edits import base_image, digest, SEED
from synth.measure import evaluate, select

GROUPS = np.arange(576).reshape(12, 2, 12, 2).transpose(0, 2, 1, 3).reshape(-1, 4)
VAR = ("base", "defect", "light")


def population():
    rows = select(ROOT / "roles/manifest.jsonl", PRODUCTS, 0, 16, 1, 0)
    return [
        dict(row, part="train" if i % 16 < 10 else "val" if i % 16 < 12 else "test")
        for i, row in enumerate(rows)
    ]


def edit_at(row, base, t):
    rng = np.random.default_rng(int(digest(f"D3/{SEED}/{row['id']}/{t}".encode())[:16], 16))
    block = int(rng.integers(2, 10) * 12 + rng.integers(2, 10))
    a, b = rng.choice(4, 2, replace=False).tolist()
    candidates = GROUPS[block, [a, b]].tolist()
    edited = int(rng.integers(2))
    target = candidates[edited]
    y, x = np.array(divmod(target, 24)) * 28 + rng.integers(9, 19, 2)
    theta = float(rng.uniform(-np.pi, np.pi))
    width = float(rng.uniform(0.65, 1.45))
    length = float(rng.uniform(4.5, 9.5))
    amplitude = float(rng.uniform(60, 145))
    yy, xx = np.mgrid[-16:17, -16:17]
    u, v = xx * np.cos(theta) + yy * np.sin(theta), yy * np.cos(theta) - xx * np.sin(theta)
    family = "ring" if row["part"] == "test" and t >= 6 else "scratch"
    if family == "scratch":
        shape = np.exp(-0.5 * ((u / length) ** 8 + (v / width) ** 2))
    else:
        shape = np.exp(-0.5 * ((np.hypot(u, v) - length * 0.60) / width) ** 2)
    smooth = np.exp(-0.5 * ((u / 5.0) ** 2 + (v / 4.0) ** 2))
    win = np.s_[y - 16 : y + 17, x - 16 : x + 17, :]
    tile = np.asarray(base)[win].astype(float)
    sign = 1 if np.average(tile.mean(-1), weights=shape) < 127.5 else -1
    norm = 1 if t % 2 else 2

    def render(profile, amp):
        image = (tile + sign * amp * profile[..., None]).round().clip(0, 255)
        return image, float(np.linalg.norm((image - tile).ravel(), ord=norm))

    defect, target_energy = render(shape, amplitude)
    lo, hi = 0.0, 255.0
    for _ in range(16):
        mid = (lo + hi) / 2
        light, energy = render(smooth, mid)
        if energy < target_energy:
            lo = mid
        else:
            hi = mid
    assert abs(energy / target_energy - 1) < 0.02
    ims = [base]
    for arr in (defect, light):
        pix = np.asarray(base).copy()
        pix[win] = arr
        ims.append(Image.fromarray(pix))
    count = int((defect != tile).any(-1).sum())
    assert 0 < count < 0.0025 * 672**2
    meta = dict(
        t=t,
        block=block,
        candidates=candidates,
        phase=a,
        edited=edited,
        xy=[int(x), int(y)],
        angle=theta,
        width=width,
        length=length,
        amplitude=amplitude,
        polarity=sign,
        norm=norm,
        energies=[target_energy, energy],
        changed=count,
        family=family,
        rgb=[digest(im.tobytes()) for im in ims],
    )
    return ims, meta


def intervention(meta):
    a = GROUPS[:, meta["phase"]].copy()
    b = a.copy()
    b[meta["block"]] = meta["candidates"][1]
    assert a[meta["block"]] == meta["candidates"][0] and sum(a != b) == 1
    return a, b


def embed(prep):
    return prep["blocks"][16].float().mean(1), prep["visual"].float()


def reference(engine, product):
    refs = product_rows(product, domain="manifest" if product in PRODUCTS else "extension", roles=("ref",))[
        "ref"
    ]
    return [
        F.normalize(torch.stack(arr), dim=-1)
        for arr in zip(*[embed(engine.prepare(load_rgb(r), taps=(16,))) for r in refs])
    ]


def features(image, prep, bank):
    device = prep["visual"].device
    x = torch.as_tensor(np.array(image), device=device, dtype=torch.float32).mean(-1) / 255
    side = image.width // 28
    cells = x.view(side, 28, side, 28).transpose(1, 2).reshape(side**2, 28, 28)
    hd = torch.diff(cells, dim=2).abs()
    vd = torch.diff(cells, dim=1).abs()
    vec = [
        cells.mean((1, 2)),
        cells.std((1, 2)),
        hd.mean((1, 2)),
        vd.mean((1, 2)),
        hd.amax((1, 2)),
        vd.amax((1, 2)),
    ]
    for rep, ref in zip(embed(prep), bank):
        unit = F.normalize(rep, dim=-1)
        same = (ref * unit).sum(-1).max(0).values
        best = (unit @ ref.flatten(0, 1).T).amax(1)
        vec.extend([rep.norm(dim=-1), 1 - same, 1 - best])
    values = torch.stack(vec, dim=-1)
    local = F.avg_pool2d(values.T.reshape(1, -1, side, side), 3, 1, 1, count_include_pad=False)
    residual = values - local.flatten(2)[0].T
    return torch.cat((values, residual), -1).cpu().numpy()


def reconstruction(prep, meta):
    rows = prep["visual"][GROUPS[meta["block"]]].float()
    choices = prep["visual"][meta["candidates"]].float()
    diff = (choices[:, None] - rows[None]).square().mean((1, 2))
    return float(diff[0] - diff[1])


@torch.inference_mode()
def collect(engine, row, bank, count):
    base = base_image(load_rgb(row))
    normal = engine.prepare(base, taps=(16,))
    clean = features(base, normal, bank)
    records, cache = [], {}
    arrays = []
    for t in range(count):
        ims, meta = edit_at(row, base, t)
        pair = intervention(meta)
        labels = {}
        feats = []
        for v, im in zip(VAR, ims):
            if v == "base":
                p, f = normal, clean
            else:
                p = engine.prepare(im, taps=(16,))
                f = features(im, p, bank)
            feats.append(f)
            if v == "defect":
                meta["recon"] = reconstruction(p, meta)
            responses = []
            for ix in pair:
                key = tuple(ix)
                if v == "base" and key in cache:
                    score = cache[key]
                else:
                    score = evaluate(engine, p, ix, ix)["score"]
                    if v == "base":
                        cache[key] = score
                responses.append(score)
            labels[v] = responses
        records.append(dict(id=row["id"], product=row["product"], part=row["part"], edit=meta, scores=labels))
        arrays.append(feats)
    arr = np.asarray(arrays)
    assert arr.shape == (count, 3, 576, 24) and np.isfinite(arr).all()
    np.save(OUT / (row["id"] + ".npy"), arr)
    return records


@torch.inference_mode()
def main():
    from engine import Engine

    parser = argparse.ArgumentParser()
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--stop", type=int, default=16)
    args = parser.parse_args()
    assert 0 <= args.shard < args.shards and 0 <= args.start < args.stop <= 16
    pop = population()
    rows = [r for i, r in enumerate(pop) if args.start <= i % 16 < args.stop][args.shard :: args.shards]
    assert rows
    save("selection.json", dict(ids=[r["id"] for r in rows], args=vars(args), seed=SEED))
    engine = Engine()
    prev = None
    with (OUT / "teacher.jsonl").open("x") as f:
        for i, row in enumerate(rows):
            expired()
            if prev != row["product"]:
                bank = reference(engine, row["product"])
                prev = row["product"]
            start = perf_counter()
            data = collect(engine, row, bank, 12)
            for obs in data:
                print(json.dumps(obs, allow_nan=False), file=f, flush=True)
            print(i + 1, len(rows), row["product"], row["part"], perf_counter() - start, flush=True)
    save("summary.json", dict(items=len(rows), triplets=len(rows) * 12, feature_dim=24))


if __name__ == "__main__":
    main()
