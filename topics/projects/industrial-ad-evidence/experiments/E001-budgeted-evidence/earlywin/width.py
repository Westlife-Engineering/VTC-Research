"""K21. Stable public readout for the nested 7B 392 budgets and full-image control."""

import argparse
import csv
from dataclasses import dataclass
import numpy as np
import torch
from accelerated.front import Layout
from common import OUT, expired, parent_file, read_jsonl, save, sha
from contrast.standalone import VisualOnly
from earlywin.cached import Cached
from earlywin.core import PRODUCTS6
from evidence.verify import groups
from kernels import packed
from roles.data import load_rgb
from scorecard import parents, read, table

DEPTHS = (8, 12, 14, 16, 18, 20, 23)
PLANS = {256: "quarter", 384: "half", 512: "large"}
ARMS = tuple(s + str(w) for s in ("mean", "fixed") for w in PLANS) + ("full",)
FILL = -10000.0


def load(job):
    """Return p,rows,h,g,ref,maps with maps[(arm,int_depth)] aligned to rows+h."""
    cfg = read(job, "design.json")
    p = cfg["product"]
    rows, h, g, ref = groups(p)
    assert not cfg["pilot"] and cfg["ids"] == [r["id"] for r in rows + h]
    assert cfg["refs"] == [r["id"] for r in ref]
    assert tuple(cfg["arms"]) == ARMS and tuple(cfg["depths"]) == DEPTHS and cfg["fill"] == FILL
    maps = np.load(parent_file(job, "maps.npy"), allow_pickle=False)
    assert maps.shape == (len(rows + h), len(ARMS), len(DEPTHS), 196) and maps.dtype == np.float32
    hashes = list(csv.DictReader(parent_file(job, "checks.csv").open()))
    for x, r, c in zip(maps, rows + h, hashes, strict=True):
        assert c["id"] == r["id"] and c["sha"] == sha(x.tobytes())
    validate(maps)
    maps.setflags(write=False)
    return (
        p,
        rows,
        h,
        g,
        ref,
        {(arm, k): maps[:, i, j] for i, arm in enumerate(ARMS) for j, k in enumerate(DEPTHS)},
    )


def validate(maps):
    assert np.isfinite(maps).all()
    keep = maps != FILL
    assert np.all(keep == keep[:, :, :1, :])
    assert np.all(keep.sum(-1) == np.array([64, 96, 128, 64, 96, 128, 196])[None, :, None])
    assert np.all(keep[:, :2] <= keep[:, 1:3]) and np.all(keep[:, 3:5] <= keep[:, 4:6])
    assert np.all(keep[:, 3:6] == keep[:1, 3:6])
    assert np.all((maps[keep] >= -1e-5) & (maps[keep] <= 2.00001))


@dataclass
class Cursor:
    x: torch.Tensor
    rot: tuple
    ix: torch.Tensor
    grid: torch.Tensor
    selected: torch.Tensor
    plan: str
    layer: int = 0


class Wide(Cached):
    def __init__(self, layout, images, depths=DEPTHS):
        super().__init__(layout, images, depths)
        self.rectangles = {n: self.mask[:, :n].contiguous() for n in PLANS}
        self.fixed_ids = {n: self.model.win.pick(self.model.win.center, plan) for n, plan in PLANS.items()}

    def start(self, im, arm):
        assert arm in ARMS
        state = self.layout.begin(im)
        if arm == "full":
            return state
        n = int(arm[-3:])
        plan = PLANS[n]
        w = self.model.win
        if arm.startswith("fixed"):
            ix = self.fixed_ids[n]
        else:
            q = torch.nn.functional.normalize(state.x.float(), dim=-1)
            distances = 1 - (self.model.patches * q[None]).sum(-1)
            ix = w.pick((distances @ w.mean.T).amin(0), plan)
        x = state.x.index_select(0, ix)
        rot = tuple(v.index_select(0, ix) for v in state.rotary)
        grid = self.layout.order.index_select(0, ix[::4] // 4)
        sel = torch.zeros(196, dtype=torch.bool, device=ix.device)
        sel[grid] = True
        return Cursor(x, rot, ix, grid, sel, plan)

    def advance(self, st, target):
        assert st.layer <= target <= 23
        if not isinstance(st, Cursor):
            return self.layout.advance(st, target)
        self.rect = self.rectangles[len(st.ix)]
        for layer in range(st.layer, target):
            block = self.layout.e.vi.blocks[layer]
            if layer in (7, 15):
                st.x = self.kv_step(block, layer, st.x, st.rot, st.ix)
            else:
                st.x = packed._step(block, st.x, st.rot, self.model.win.plans[st.plan])
            st.layer = layer + 1
        return st

    def read_map(self, st):
        bank = self.model.banks[st.layer]
        if not isinstance(st, Cursor):
            return bank(st.raster())
        dense = st.x.new_zeros((196, 4, 1280))
        dense.index_copy_(0, st.grid, st.x.view(-1, 4, 1280))
        return bank(dense).masked_fill(~st.selected, FILL)

    def maps(self, im, arm):
        st = self.start(im, arm)
        return torch.stack([self.read_map(self.advance(st, k)) for k in self.depths])


def controls(k15, m02, p, rows, h, refs):
    a = read(k15)
    checks = {r["id"]: r["sha"] for r in csv.DictReader(parent_file(k15, "checks.csv").open())}
    short = np.load(parent_file(k15, p + ".npy"))
    assert all(sha(x.tobytes()) == checks[r["id"]] for r, x in zip(rows, short, strict=True))
    full_id = read(m02)["index"][p]["392"]["7B"]
    cfg = read(full_id, "design.json")
    assert cfg["references"] == [r["id"] for r in refs]
    with np.load(parent_file(full_id, "arrays.npz")) as f:
        gold = f["maps"]
    rec = read_jsonl(parent_file(full_id, "predictions.jsonl"))
    for x, r, c in zip(gold, rows + h, rec, strict=True):
        assert c["id"] == r["id"] and c["sample_hash"] == sha(x.tobytes())
    c15 = [a["arms"].index(t + "_cache_both") for t in ("mean", "fixed")]
    keys = [k for k in DEPTHS if k in cfg["depths"]]
    return short[:, c15], gold[:, [cfg["depths"].index(k) for k in keys]], keys


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("product", choices=PRODUCTS6)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    p = args.product
    k15, source, m02 = parents()[:3]
    rows, h, g, ref = groups(p)
    short, full, layers = controls(k15, m02, p, rows, h, ref)
    items = rows + h
    idx = [0, 1, 15, 16, len(rows) - 1, len(rows), len(items) - 1] if args.pilot else list(range(len(items)))
    layout = Layout(VisualOnly(source, "7B"), 392)
    service = Wide(layout, list(map(load_rgb, ref)))
    save(
        "design.json",
        dict(
            product=p,
            arms=ARMS,
            depths=DEPTHS,
            fill=FILL,
            pilot=args.pilot,
            refs=[r["id"] for r in ref],
            ids=[items[i]["id"] for i in idx],
            controls=dict(k15=k15, m02=m02, depths=layers),
            budget=PLANS,
        ),
    )
    maps = []
    checks = []
    for j, i in enumerate(idx):
        expired()
        im = load_rgb(items[i])
        raw = torch.stack([service.maps(im, a) for a in ARMS]).cpu().numpy()
        np.testing.assert_array_equal(raw[-1, [DEPTHS.index(k) for k in layers]], full[i])
        if i < len(rows):
            np.testing.assert_array_equal(raw[[1, 4]][:, [DEPTHS.index(k) for k in (8, 16, 23)]], short[i])
        maps.append(raw)
        checks.append(
            dict(id=items[i]["id"], sha=sha(raw.tobytes()), match_m02=True, match_k15=i < len(rows))
        )
        if j % 20 == 0:
            print(p, j, len(idx), flush=True)
    result = np.stack(maps)
    validate(result)
    table("checks.csv", checks)
    np.save(OUT / "maps.npy", result)
    save(
        "summary.json",
        dict(
            product=p,
            n=len(checks),
            matched_m02=len(checks),
            matched_k15=sum(int(i < len(rows)) for i in idx),
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


if __name__ == "__main__":
    main()
