"""R12. FP16 geometry audit with a frozen full-image block-18 outlier threshold."""

import argparse
import ast
import json

import numpy as np
import torch
import torch.nn.functional as F

from common import EXPAND, PRODUCTS, OUT, expired, save, parent_file
from engine import Engine
from evidence.verify import groups
from focus.faithful import grid672, geometry
from focus.frozen import step
from focus.patches import indices, crop, raw, project, resample
from focus.precision import reorder
from kernels import packed
from roles.data import load_rgb
from vision import prefix
from vision.grid import neighbors

ARMS = ("absolute", "position", "order", "both", "repair", "placebo")


def full(e, im):
    st = packed.start(e, im, 672)
    ctx = {}
    for layer in (7, 15):
        z = packed.advance(e, st, layer).raster().view(2304, 1280)
        block = e.vi.blocks[layer]
        mod = block.attn
        _, k, v = mod.qkv(block.norm1(z)).reshape(2304, 3, mod.num_heads, -1).unbind(1)
        ctx[layer] = (k.contiguous(), v.contiguous())
    tap = packed.advance(e, st, 18).raster()
    baseline = packed.advance(e, st, 20).raster()
    return ctx, tap, baseline


def partial(e, im, loc, ctx, position, order):
    st = packed.start(e, crop(im, loc, 12), 336)
    if not position:
        st.rotary = geometry(e, loc)
    for layer in (7, 15):
        packed.advance(e, st, layer)
        if order:
            step(e, st, ctx, loc)
        else:
            reorder(e, st, ctx, loc, *grid672(e))
    return packed.advance(e, st, 18)


def fix(e, st, tap, where):
    from dataclasses import replace

    t = st.raster().reshape(-1, 1280)
    t[where] = tap.view(-1, 1280)[where]
    x = t.view(-1, 4, 1280).index_select(0, st.inverse.argsort()).flatten(0, 1)
    s = replace(st, x=x)
    return packed.advance(e, s, 20).raster()


def analyze(e, im, loc, actual, refs, near, perm):
    ctx, tap, total = actual
    ix = torch.tensor(indices(np.array(loc), 12), device=e.device)
    bank = refs.index_select(1, ix).flatten(1, 2)
    base = total.index_select(0, ix)
    target = tap.index_select(0, ix)
    threshold = tap.float().norm(dim=-1).median() * 10
    norm0 = target.float().norm(dim=-1)
    truths = norm0 > threshold
    q = [base]
    norms = [norm0]
    for position, order in ((True, False), (False, True), (True, True)):
        st = partial(e, im, loc, ctx, position, order)
        z = st.raster().float().norm(dim=-1)
        norms.append(z)
        if position and order:
            switched = (truths != (z > threshold)).flatten()
            size = int(switched.sum())
            other = perm[~switched[perm]][:size]
            assert len(other) == size
            alt = [fix(e, st, target, k) for k in (switched, other)] if size else None
        q.append(packed.advance(e, st, 20).raster())
    q.extend(alt if alt else [q[-1], q[-1]])
    units = [F.normalize(v.float(), dim=-1) for v in q]
    cos = torch.stack([1 - (v * units[0]).sum(-1) for v in units])
    heat = torch.stack([prefix.visual_map(v, bank, near) for v in q])
    return dict(
        norm=torch.stack(norms).cpu().numpy(),
        cut=float(threshold),
        cos=cos.cpu().numpy(),
        heat=heat.cpu().numpy(),
        grid=ix.cpu().numpy(),
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("product", choices=PRODUCTS + EXPAND)
    parser.add_argument("--reference-only", action="store_true")
    a = parser.parse_args()
    p = a.product
    source, r07, *_ = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    index = json.loads(parent_file(r07, "summary.json").read_text())["index"]
    checks = json.loads(parent_file(index[p], "summary.json").read_text())["checks"]
    rows, h, g, refs = groups(p)
    data = rows + h
    origin = project(raw(source, p, data, 392), 12)[0]
    torch.backends.cuda.matmul.allow_tf32 = False
    e = Engine()
    ref_images = [resample(load_rgb(r), False) for r in refs]
    enc = [full(e, im) for im in ref_images]
    bank = torch.stack([prefix.normalized(v[2]).view(576, 4, 1280) for v in enc])
    near = neighbors(336, e.device)
    perm = torch.tensor(np.random.default_rng(32749).permutation(576), device=e.device)
    out = []
    for key, obj in checks.items():
        loc = ast.literal_eval(key)
        m = analyze(e, ref_images[0], loc, enc[0], bank, near, perm)
        assert abs(m["cos"][3].max() - obj["worst"]) < 1e-6
        out.append(m)
    print(p, len(checks), "reference")
    if not a.reference_only:
        for i, r in enumerate(data):
            expired()
            image = resample(load_rgb(r), False)
            loc = tuple(map(int, origin[i]))
            out.append(analyze(e, image, loc, full(e, image), bank, near, perm))
            if i % 25 == 0:
                print(p, i, len(data), flush=True)
    values = {k: np.stack([r[k] for r in out]) for k in out[0]}
    for arr in values.values():
        assert np.isfinite(arr).all()
    np.savez(OUT / "observations.npz", **values)
    flips = values["norm"] > values["cut"][:, None, None, None]
    switches = flips[:, 1:, :, :] != flips[:, :1, :, :]
    save(
        "spec.json",
        dict(
            product=p,
            arms=ARMS,
            refs=[r["id"] for r in refs],
            layouts=list(checks),
            ids=[] if a.reference_only else [r["id"] for r in data],
            source=source,
        ),
    )
    save(
        "summary.json",
        dict(
            product=p,
            n=len(out),
            ref=len(checks),
            worst=values["cos"].max((0, 2, 3)).tolist(),
            flips=switches.sum((0, 2, 3)).tolist(),
        ),
    )


if __name__ == "__main__":
    main()
