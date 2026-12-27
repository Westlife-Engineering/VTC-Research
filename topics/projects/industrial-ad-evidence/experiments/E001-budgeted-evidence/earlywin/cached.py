"""K15. Read only 384 queries from the full 784-position keys and values."""

import argparse
import numpy as np
import torch
from accelerated.front import Layout
from common import OUT, expired, save, sha
from contrast.standalone import VisualOnly
from earlywin.bridge import Bridge
from earlywin.core import DEPTHS, PRODUCTS6, population
from earlywin.score import collect
from kernels import packed
from roles.data import load_rgb
from scorecard import parents, read, table

ARMS = ("mean_cache_8", "mean_cache_both", "fixed_cache_both")


def project(block, x, rot):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

    mod = block.attn
    q, k, v = mod.qkv(block.norm1(x)).reshape(len(x), 3, mod.num_heads, -1).unbind(1)
    q, k = apply_rotary_pos_emb_vision(q, k, *rot)
    return q, k, v


class Cached(Bridge):
    def __init__(self, layout, images, depths=DEPTHS):
        super().__init__(layout, images, depths)
        self.stored = {}
        for layer, x in self.pool.items():
            _, k, v = project(layout.e.vi.blocks[layer], x, layout.meta[0])
            self.stored[layer] = k.contiguous(), v.contiguous()
        self.kv_bytes = sum(t.numel() * t.element_size() for z in self.stored.values() for t in z)
        self.rect = self.mask[:, :384].contiguous()
        del self.states, self.pool, self.model.cache

    def kv_step(self, block, layer, x, rot, ix):
        q, k, v = project(block, x, rot)
        sk, sv = self.stored[layer]
        keys = sk.index_copy(0, ix, k)
        values = sv.index_copy(0, ix, v)
        out = packed.batch(q[None], keys[None], values[None], self.rect)
        y = x + block.attn.proj(out.reshape(len(x), -1))
        return y + block.mlp(block.norm2(y))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    root, source = parents()[:2]
    index = read(root)["index"]
    layout = Layout(VisualOnly(source, "7B"), 392)
    checks = []
    for p in (("bottle_cap",) if args.pilot else PRODUCTS6):
        refs, rows = population(p)
        _, _, _, choices, _ = collect(index[p])
        images = list(map(load_rgb, refs))
        service = Cached(layout, images)
        kv = service.kv_bytes
        if args.pilot:
            control = Bridge(layout, images)
        output = []
        for i, row in enumerate(rows[:16] if args.pilot else rows):
            expired()
            im = load_rgb(row)
            maps = []
            for tag in ARMS:
                heat, sel = service.run(im, tag, i)
                assert np.array_equal(sel.cpu().numpy(), choices[tag.split("_")[0]][i])
                maps.append(heat)
                if args.pilot:
                    expected, _ = control.run(im, tag.replace("cache", "pool"), i)
                    print(tag, i, (heat - expected).abs().amax(1).tolist(), flush=True)
            result = torch.stack(maps).cpu().numpy()
            assert np.isfinite(result).all()
            output.append(result)
            checks.append(dict(id=row["id"], sha=sha(result.tobytes())))
        np.save(OUT / (p + ".npy"), np.stack(output))
        print(p, len(output), flush=True)
        del service
    table("checks.csv", checks)
    save(
        "summary.json",
        dict(index=index, arms=ARMS, n=len(checks), depths=DEPTHS, kv_bytes=kv, pilot=args.pilot),
    )


if __name__ == "__main__":
    main()
