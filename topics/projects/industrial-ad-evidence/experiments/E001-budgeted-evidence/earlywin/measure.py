"""K02. Actual prefix skipping; hold primitive patch budget fixed."""

import argparse
import json
import numpy as np
import torch
import torch.nn.functional as F
from accelerated.front import Layout
from common import OUT, save, expired, sha
from contrast.standalone import VisualOnly
from earlywin.core import Early, population, DEPTHS, PRODUCTS6
from earlywin.pilot import original
from earlywin.small import Uniform
from roles.data import load_rgb
from scorecard import parents, table

ARMS = (
    "full",
    "raw",
    "fit",
    "mean",
    "fixed",
    "random",
    "random2",
    "first",
    "inner",
    "inner_center",
    "inner_random",
    "rounding",
)


def actions(model, st, i):
    donor, peak, mean = model.propose(st)
    fit = (peak - model.mu) / model.sd
    rng = np.random.default_rng([12821, i])
    random = torch.tensor(rng.uniform(size=(2, 16)), device=st.x.device)
    w = model.win
    for arm in ARMS[1:]:
        v = {
            "fit": fit,
            "mean": mean,
            "fixed": w.center,
            "random": random[0],
            "random2": random[1],
            "inner_center": w.center,
            "inner_random": random[0],
        }.get(arm, peak)
        plan = "inner" if arm.startswith("inner") else "half"
        yield arm, plan, w.pick(v, plan), model.ones if arm == "first" else donor


def diagnostics(st, base, idx):
    chosen = st.x.index_select(0, idx)
    expect = base.index_select(0, idx)
    all_dist = 1 - (F.normalize(st.x.float(), dim=-1) * F.normalize(base.float(), dim=-1)).sum(-1)
    dist = all_dist.index_select(0, idx)
    return torch.stack(
        [
            dist.mean(),
            dist.max(),
            (chosen - expect).abs().max(),
            (all_dist.sum() - dist.sum()) / (len(base) - len(idx)),
        ]
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("product", choices=PRODUCTS6)
    parser.add_argument("--pilot", action="store_true")
    a = parser.parse_args()
    p = a.product
    root, source = parents()[:2]
    refs, rows = population(p)
    if a.pilot:
        rows = rows[:16]
    gold = original(root, p, refs, rows)
    e = VisualOnly(source, "7B")
    lay = Layout(e, 392)
    ims = list(map(load_rgb, refs))
    model = Early(lay, ims)
    model.fit(list(map(load_rgb, rows[:16])))
    small = Uniform(lay, ims)
    save(
        "design.json",
        dict(
            product=p,
            model="7B",
            source=root,
            arms=ARMS,
            depths=DEPTHS,
            ids=[r["id"] for r in rows],
            refs=[r["id"] for r in refs],
            pilot=a.pilot,
            mu=model.mu.tolist(),
            sd=model.sd.tolist(),
            raw_sd=model.raw_sd.tolist(),
            prefix_columns=[
                "selected_avg_cosine_distance",
                "selected_max_cosine_distance",
                "selected_max_abs",
                "dropped_avg_cosine_distance",
            ],
        ),
    )
    output = []
    checks = []
    with (OUT / "samples.jsonl").open("x") as stream:
        for i, row in enumerate(rows):
            expired()
            im = load_rgb(row)
            st = lay.begin(im)
            base = lay.advance(lay.resume(st.x, 0), 7).x
            # Full-window recovery uses the same selection, native rotary and scatter code.
            all_idx = model.win.pick(model.win.center, "all")
            restored = model.resume(st, all_idx, model.ones, "all")
            assert torch.equal(base, restored.x)
            full = model.finish(restored)
            assert np.array_equal(full.cpu().numpy(), gold[i])
            proposals = model.propose(st)
            heat = [full]
            picks = [torch.ones(16, dtype=torch.bool, device=e.device)]
            diffs = [torch.zeros(4, device=e.device)]
            for arm, plan, index, donor in actions(model, st, i):
                state = model.resume(st, index, donor, plan)
                if arm == "rounding":
                    state.x = base.index_copy(0, index, state.x.index_select(0, index))
                selected = torch.zeros(16, dtype=torch.bool, device=e.device)
                selected[model.win.labels[index]] = True
                picks.append(selected)
                diffs.append(diagnostics(state, base, index))
                heat.append(model.finish(state))
            values = dict(
                maps=torch.stack(heat),
                chosen=torch.stack(picks),
                drift=torch.stack(diffs),
                uniform=small(im),
                donor=proposals[0],
                peak=proposals[1],
                mean=proposals[2],
            )
            result = {k: v.cpu().numpy() for k, v in values.items()}
            output.append(result)
            print(
                json.dumps(
                    dict(id=row["id"], match=True, hashes={k: sha(v.tobytes()) for k, v in result.items()})
                ),
                file=stream,
                flush=True,
            )
            checks.append(dict(id=row["id"], full_error=0, layer7_exact=True))
            if i % 10 == 0:
                print(p, i, len(rows), flush=True)
    table("checks.csv", checks)
    values = {k: np.stack([r[k] for r in output]) for k in output[0]}
    assert all(np.isfinite(v).all() for v in values.values())
    np.savez(OUT / "observations.npz", **values)
    save(
        "summary.json",
        dict(
            product=p,
            n=len(output),
            reference_bytes=model.cost,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            full_recovered=len(checks),
        ),
    )


if __name__ == "__main__":
    main()
