"""DOSE4. Intervention only inside local attention, always on a fixed 36 by 64 tensor."""

import sys
from functools import lru_cache
import numpy as np
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision
from common import OUT, expired, save, parent_file, read_jsonl, sha
from contrast.standalone import VisualOnly
from dose.geometry import edits, view
from dose.measure import qwen
from kernels import packed
from roles.data import load_rgb
from scale.factor import Radii
from scorecard import parents, read
from susceptibility.design import population

SIZE = 672
ARMS = {"mask": ("base", "base"), "order": ("order", "order")}
for sign in ("P", "M"):
    ARMS.update({"early" + sign: (sign, "base"), "late" + sign: ("base", sign), "both" + sign: (sign, sign)})


def routing(name):
    """from native Qwen window-major merger order to requested local attention row order."""
    delta = dict(base=0, order=0, P=1, M=-1)[name]
    y, x = np.unravel_index(np.arange(24**2), (24, 24))

    def sort(y, x):
        labels = ((y % 24) // 4) * 6 + (x % 24) // 4
        return (labels * 16 + (y % 4) * 4 + x % 4).argsort()

    origin = sort(y, x)
    perm = sort(y - delta, x + delta)
    y1 = y - delta
    x1 = x + delta
    group = (y1 // 4 + 1) * 9 + (x1 // 4 + 1)
    target = np.repeat(group[origin], 4)
    where = origin.argsort()[perm]
    ids = (4 * where[:, None] + np.arange(4)).reshape(36, 64)
    if name == "order":
        ids = ids[::-1, ::-1].copy()
    labels = target[ids]
    ok = labels[:, :, None] == labels[:, None, :]
    np.testing.assert_array_equal(np.sort(ids.ravel()), np.arange(2304))
    assert ok.any(-1).all()
    assert ok.all() == (delta == 0)
    np.testing.assert_array_equal(ok.sum(-1), np.bincount(target)[labels])
    assert len(np.unique(labels)) == (36 if not delta else 49)
    return origin, ids.reshape(-1), ok


@lru_cache(maxsize=8)
def local(name, device):
    _, perm, ok = routing(name)
    return (
        torch.tensor(perm, device=device),
        torch.tensor(perm.argsort(), device=device),
        torch.tensor(ok[:, None], device=device),
    )


def step(block, x, rotary, name):
    mod = block.attn
    q, k, v = mod.qkv(block.norm1(x)).reshape(len(x), 3, mod.num_heads, -1).unbind(1)
    q, k = apply_rotary_pos_emb_vision(q, k, *rotary)
    key, inverse, mask = local(name, x.device)

    def order(z):
        return z.index_select(0, key).reshape(36, 64, mod.num_heads, -1)

    z = packed.batch(order(q), order(k), order(v), mask).index_select(0, inverse)
    y = x + mod.proj(z.reshape(len(x), -1))
    return y + block.mlp(block.norm2(y))


def extract(e, im, arm, check=False):
    st = packed.start(e, view(im, "raw", SIZE), SIZE, check=check)
    if check:
        np.testing.assert_array_equal(st.inverse.cpu().numpy(), routing("base")[0].argsort())
    for i, block in enumerate(e.vi.blocks[:20]):
        if i in (7, 15):
            st.x = packed._step(block, st.x, st.rotary, None)
        else:
            name = ARMS[arm][int(i >= 8)]
            st.x = step(block, st.x, st.rotary, name)
        st.layer = i + 1
    return st.raster()


@torch.inference_mode()
def main():
    arm = sys.argv[1]
    reference, asset = parents()[:2]
    cfg = read(reference)
    assert cfg["name"] == "raw" and cfg["asset"] == asset and cfg["kind"] == "3B" and 672 in cfg["sides"]
    refs, stats, bases = population(cfg["product"])
    for k, rows in (("refs", refs), ("stats", stats), ("base", bases)):
        assert cfg[k] == [r["id"] for r in rows]
    prior = read_jsonl(parent_file(reference, "edits.jsonl"))
    net = VisualOnly(asset, "3B")
    meta = dict(
        arm=arm,
        reference=reference,
        asset=asset,
        layers=ARMS[arm],
        side=SIZE,
        seed=9501,
        masks={
            n: dict(valid=int(routing(n)[2].sum()), hash=sha(routing(n)[2].tobytes()))
            for n in ("base", "order", "P", "M")
        },
    )
    save("design.json", meta)
    bank = Radii(torch.stack([extract(net, load_rgb(r), arm, i == 0) for i, r in enumerate(refs)]), SIZE)

    def score(im):
        expired()
        v = qwen(bank, extract(net, im, arm)).cpu().numpy()
        assert np.isfinite(v).all()
        return v

    fit = np.stack([score(load_rgb(r)) for r in stats])
    np.save(OUT / "fit.672.npy", fit)
    idx = 0
    store = []
    for i, row in enumerate(bases):
        im = load_rgb(row)
        scores = [score(im)]
        for desc, pair in edits(im, i):
            assert desc == prior[idx]
            idx += 1
            scores.extend(score(item) for item in pair)
        print(arm, i, idx, flush=True)
        store.append(np.stack(scores))
    assert idx == len(prior)
    maps = np.stack(store)
    np.save(OUT / "maps.672.npy", maps)
    x = np.load(parent_file(reference, "maps.672.npy"))
    y = np.load(parent_file(reference, "fit.672.npy"))
    assert maps.shape == x.shape and fit.shape == y.shape
    save(
        "summary.json",
        dict(
            **meta,
            exact=bool(np.array_equal(maps, x) and np.array_equal(y, fit)),
            map_max=float(np.abs(maps - x).max()),
            map_mae=float(np.abs(maps - x).mean()),
            fit_max=float(np.abs(fit - y).max()),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20
        ),
    )


if __name__ == "__main__":
    main()
