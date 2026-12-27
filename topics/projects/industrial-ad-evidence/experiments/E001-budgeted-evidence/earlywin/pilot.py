"""K01. Identity and first-block cost checks. Pilot data only."""

import json
from time import perf_counter
import torch
import numpy as np
from accelerated.front import Layout
from common import OUT, parent_file, save, sha
from contrast.standalone import VisualOnly
from earlywin.core import population, Early, DEPTHS
from roles.data import load_rgb
from scorecard import read, parents, table


def original(root, p, refs, rows):
    source = read(root)["index"][p]["392"]["7B"]
    cfg = read(source, "design.json")
    assert cfg["references"] == [r["id"] for r in refs]
    with np.load(parent_file(source, "arrays.npz"), allow_pickle=False) as f:
        maps = f["maps"][: len(rows)]
    with parent_file(source, "predictions.jsonl").open() as stream:
        for r, v in zip(rows, maps, strict=True):
            entry = json.loads(next(stream))
            assert entry["id"] == r["id"] and entry["sample_hash"] == sha(v.tobytes())
    return maps[:, [cfg["depths"].index(k) for k in DEPTHS]]


@torch.inference_mode()
def main():
    root, asset = parents()[:2]
    p = "bottle_cap"
    refs, rows = population(p)
    target = original(root, p, refs, rows)
    e = VisualOnly(asset, "7B")
    layout = Layout(e, 392)
    model = Early(layout, list(map(load_rgb, refs)))
    model.fit(list(map(load_rgb, rows[:16])))
    results = []
    for i in range(12):
        im = load_rgb(rows[i])
        state = layout.begin(im)
        full = layout.advance(layout.resume(state.x, 0), 7).x
        for name in ("dense", "all", "half", "quarter", "large"):
            torch.cuda.synchronize()
            start = perf_counter()
            st = layout.begin(im)
            if name == "dense":
                st = layout.advance(st, 7)
                index = model.win.all
            else:
                donor, peak, _ = model.propose(st)
                index = model.win.pick((peak - model.mu) / model.sd, name)
                st = model.resume(st, index, donor, name)
            torch.cuda.synchronize()
            prefix = (perf_counter() - start) * 1000
            x = st.x
            heat = model.finish(st)
            torch.cuda.synchronize()
            elapsed = (perf_counter() - start) * 1000
            err = abs(heat.cpu().numpy() - target[i]).max(1)
            gap = (x.index_select(0, index) - full.index_select(0, index)).abs()
            if name in ("all", "dense"):
                assert gap.max() == 0 and err.max() == 0
            results.append(
                dict(
                    id=rows[i]["id"],
                    arm=name,
                    n=len(index),
                    prefix=prefix,
                    total=elapsed,
                    max_b7=float(gap.max()),
                    changed=int((gap > 0).sum()),
                    max8=float(err[0]),
                    max16=float(err[1]),
                    max23=float(err[2]),
                )
            )
    table("check.csv", results)
    summary = {}
    for name in ("dense", "all", "half", "quarter", "large"):
        z = [r for r in results if r["arm"] == name][2:]
        summary[name] = {k: float(np.mean([r[k] for r in z])) for k in ("prefix", "total", "n")}
        summary[name].update(
            {k: max(r[k] for r in z) for k in ("max_b7", "changed", "max8", "max16", "max23")}
        )
        print(name, summary[name], flush=True)
    save("summary.json", dict(results=summary, bytes=model.cost, peak=torch.cuda.max_memory_allocated()))


if __name__ == "__main__":
    main()
