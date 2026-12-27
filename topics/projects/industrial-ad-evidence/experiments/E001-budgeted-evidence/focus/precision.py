"""R10. Trace single-reference reconstruction error under position and key order changes."""

import json
import ast

import numpy as np
import torch
import torch.nn.functional as F

from common import OUT, PRODUCTS, EXPAND, parent_file, save, expired
from engine import Engine
from evidence.verify import groups
from focus.context import rotate, coordinates
from focus.frozen import prepare, step
from focus.patches import resample, crop, indices
from kernels import packed
from roles.data import load_rgb
from scorecard import table


def reorder(e, st, context, loc, full_order, rotary):
    """Retain the exact full native K,V order, still only querying from the crop."""
    block = e.vi.blocks[st.layer]
    attn = block.attn
    x = st.x
    q, k, v = attn.qkv(block.norm1(x)).reshape(len(x), 3, attn.num_heads, -1).unbind(1)
    inside = torch.tensor(coordinates(loc, 12)[0], device=x.device)
    k_full, v_full = [ref.clone() for ref in context[st.layer]]
    k_full[inside] = k
    v_full[inside] = v
    k = rotate(k_full.index_select(0, full_order), *rotary)
    v = v_full.index_select(0, full_order)
    own_order = full_order.argsort()[inside]
    q = rotate(q, *[r.index_select(0, own_order) for r in rotary])
    z = packed.batch(q[None], k[None], v[None], None)
    y = x + attn.proj(z.reshape(len(x), -1))
    st.x = y + block.mlp(block.norm2(y))
    st.layer += 1


def trace(e, im, loc, fulls, context, order, rotary, position, reorder_kv):
    state = packed.start(e, crop(im, loc, 12), 336)
    if position:
        tab = torch.tensor(coordinates(loc, 12)[0], device=e.device)
        pos = order.argsort()[tab]
        state.rotary = tuple(r.index_select(0, pos).squeeze(1) for r in rotary)
    diffs = []
    ix = torch.tensor(indices(np.asarray(loc), 12), device=e.device)
    for layer in range(21):
        if layer in (8, 16):
            if reorder_kv:
                reorder(e, state, context, loc, order, rotary)
            else:
                step(e, state, context, loc)
        else:
            packed.advance(e, state, layer)
        actual = state.raster()
        expected = fulls[layer].index_select(0, ix)
        a, b = actual.float(), expected.float()
        angle = 1 - (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1)
        delta = (a - b).abs()
        worst = int(angle.argmax())
        norms = torch.stack([a.norm(dim=-1), b.norm(dim=-1)]).flatten(1)
        diffs.append(
            dict(
                layer=layer,
                changed=int((a != b).sum()),
                norm_a=float(norms[0, worst]),
                norm_b=float(norms[1, worst]),
                peak=float(norms.max()),
                worst=float(angle.max()),
                mean=float(angle.mean()),
                grid=int(ix[worst // 4]),
                child=worst % 4,
                abs_max=float(delta.max()),
            )
        )
    return diffs


@torch.inference_mode()
def main():
    run = json.loads((OUT / "config.json").read_text())["parent_run_ids"][0]
    index = json.loads(parent_file(run, "summary.json").read_text())["index"]
    e = Engine()
    traces = []
    for p in PRODUCTS + EXPAND:
        ref = groups(p)[-1]
        spec = json.loads(parent_file(index[p], "spec.json").read_text())
        assert spec["refs"] == [r["id"] for r in ref]
        im = resample(load_rgb(ref[0]), False)
        checks = json.loads(parent_file(index[p], "summary.json").read_text())["checks"]
        ctx, _ = prepare(e, im)
        st = packed.start(e, im, 672)
        order = (st.inverse.argsort()[:, None] * 4 + torch.arange(4, device=e.device)).flatten()
        rotary = tuple(v[:, None] for v in st.rotary)
        states = [packed.advance(e, st, i).raster() for i in range(21)]
        for key, target in checks.items():
            expired()
            loc = ast.literal_eval(key)
            for corrected, original in ((False, False), (True, False), (False, True), (True, True)):
                rows = trace(e, im, loc, states, ctx, order, rotary, corrected, original)
                if not corrected and not original:
                    assert abs(target["worst"] - rows[-1]["worst"]) < 1e-6
                for row in rows:
                    traces.append(
                        dict(product=p, loc=key, position=int(corrected), ordered=int(original), **row)
                    )
        print(p, len(checks), flush=True)
    table("trace.csv", traces)
    summary = {}
    for a, b in ((0, 0), (1, 0), (0, 1), (1, 1)):
        out = summary[f"{a}_{b}"] = []
        for layer in range(21):
            seq = [r for r in traces if (r["position"], r["ordered"], r["layer"]) == (a, b, layer)]
            d = dict(
                layer=layer,
                n=len(seq),
                unequal=sum(r["changed"] > 0 for r in seq),
                mean=float(np.mean([r["mean"] for r in seq])),
                worst=max(r["worst"] for r in seq),
                tape=next(r for r in seq if r["product"] == "tape" and r["loc"] == "(12, 12)"),
            )
            out.append(d)
        print(a, b, out[-1])
    save("summary.json", summary)


if __name__ == "__main__":
    main()
